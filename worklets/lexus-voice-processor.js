/**
 * LEXUS Dedicated-Thread AudioWorklet Processor
 *
 * Runs entirely on the Web Audio rendering thread (128-sample quantum = ~2.67 ms @ 48 kHz)
 * with zero per-frame allocations to eliminate main-thread buffer jitter and deliver
 * ultra-responsive speech onset and instant live barge-in:
 *  - Fractional linear downsampling (native sampleRate -> 16 kHz) + DC blocker
 *  - 256-point Radix-2 STFT (50% sqrt-Hann overlap-add, 8 ms hop)
 *  - Stationary noise floor estimation (minimum-statistics + soft-decision tracking)
 *  - Decision-Directed Wiener / Ephraim-Malah spectral noise suppression
 *  - Probabilistic VAD (vocal formant SNR, Wiener spectral flatness, vocal-band ratio, ZCR, hangover)
 *  - 280 ms denoised circular pre-roll ring + 18 s utterance capture buffer + adaptive endpointer
 *  - Zero-copy ArrayBuffer Transferable handoff to main thread only when a full utterance is ready
 */

const TARGET_SAMPLE_RATE = 16000;
const FFT_SIZE = 256; // 16 ms @ 16 kHz
const HOP_SIZE = FFT_SIZE / 2; // 128 samples = 8 ms hop
const NUM_BINS = FFT_SIZE / 2 + 1; // 129 positive-frequency bins
const SPEECH_BIN_MIN = 2; // 125 Hz
const SPEECH_BIN_MAX = 58; // 3625 Hz
const SPEECH_BIN_COUNT = SPEECH_BIN_MAX - SPEECH_BIN_MIN + 1;
const TOP_FORMANT_BIN_COUNT = 12;

const PRE_ROLL_SAMPLES = Math.floor(TARGET_SAMPLE_RATE * 0.28); // 280 ms @ 16 kHz
const MAX_CAPTURE_SAMPLES = TARGET_SAMPLE_RATE * 18; // 18 s @ 16 kHz

const SQRT_HANN = new Float32Array(FFT_SIZE);
for (let i = 0; i < FFT_SIZE; i += 1) {
  SQRT_HANN[i] = Math.sin((Math.PI * (i + 0.5)) / FFT_SIZE);
}

const BIT_REV = new Uint16Array(FFT_SIZE);
{
  const bits = Math.log2(FFT_SIZE);
  for (let i = 0; i < FFT_SIZE; i += 1) {
    let x = i;
    let rev = 0;
    for (let b = 0; b < bits; b += 1) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV[i] = rev;
  }
}

const COS_TABLE = new Float32Array(FFT_SIZE / 2);
const SIN_TABLE = new Float32Array(FFT_SIZE / 2);
for (let i = 0; i < FFT_SIZE / 2; i += 1) {
  const angle = (-2 * Math.PI * i) / FFT_SIZE;
  COS_TABLE[i] = Math.cos(angle);
  SIN_TABLE[i] = Math.sin(angle);
}

function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

function sigmoid(x) {
  if (x >= 12) return 1;
  if (x <= -12) return 0;
  return 1 / (1 + Math.exp(-x));
}

function fftRadix2(re, im, inverse) {
  const n = FFT_SIZE;
  for (let i = 0; i < n; i += 1) {
    const j = BIT_REV[i];
    if (j > i) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < half; j += 1) {
        const idx = j * step;
        const wr = COS_TABLE[idx];
        const wi = inverse ? -SIN_TABLE[idx] : SIN_TABLE[idx];
        const k = i + j + half;
        const tRe = re[k] * wr - im[k] * wi;
        const tIm = re[k] * wi + im[k] * wr;
        re[k] = re[i + j] - tRe;
        im[k] = im[i + j] - tIm;
        re[i + j] += tRe;
        im[i + j] += tIm;
      }
    }
  }

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i += 1) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

class LexusVoiceWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    // Resampler & 16 kHz hop FIFO (zero per-quantum allocation)
    this._resamplePhase = 0;
    this._dcPrevX = 0;
    this._dcPrevY = 0;
    this._hopFifo = new Float32Array(HOP_SIZE * 4);
    this._hopFifoLen = 0;
    this._prevAnalysisHalf = new Float32Array(HOP_SIZE);
    this._synthOverlap = new Float32Array(HOP_SIZE);
    this._denoisedHop = new Int16Array(HOP_SIZE);

    // STFT & Wiener Noise Suppression state
    this._fftRe = new Float32Array(FFT_SIZE);
    this._fftIm = new Float32Array(FFT_SIZE);
    this._magSq = new Float32Array(NUM_BINS);
    this._gain = new Float32Array(NUM_BINS);
    this._smoothGain = new Float32Array(NUM_BINS);
    this._noisePower = new Float32Array(NUM_BINS);
    this._minNoisePower = new Float32Array(NUM_BINS);
    this._nextMinNoisePower = new Float32Array(NUM_BINS);
    this._prevGain = new Float32Array(NUM_BINS);
    this._prevPostSnr = new Float32Array(NUM_BINS);
    this._binSnrScratch = new Float32Array(SPEECH_BIN_COUNT);

    // Circular 280 ms denoised pre-roll ring + 18 s utterance capture buffer
    this._preRollRing = new Int16Array(PRE_ROLL_SAMPLES);
    this._preRollWritePos = 0;
    this._preRollFilled = 0;
    this._capturePcm = new Int16Array(MAX_CAPTURE_SAMPLES);
    this._captureLength = 0;

    // Real-time audio-thread state machine
    this._mode = 'listening'; // 'listening' | 'busy_speaking' | 'busy_thinking' | 'suppressed'
    this._strictMode = false;
    this._recording = false;
    this._recordingInterrupted = false;
    this._suppressUntilSec = 0;
    this._bargeInReadySec = 0;

    this._frameCount = 0;
    this._minWindowCounter = 0;
    this._smoothedSpeechProb = 0;
    this._hangoverFrames = 0;
    this._noiseFloorRms = 0.008;

    this._onsetHits = 0;
    this._bargeInHits = 0;
    this._activeSpeechHops = 0;
    this._utteranceStartSec = 0;
    this._lastSpeechSec = 0;
    this._lastLevelPostSec = 0;

    this._resetState(true);

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;

      if (msg.type === 'config') {
        this._strictMode = Boolean(msg.strictMode);
      } else if (msg.type === 'mode') {
        const nextMode = msg.mode;
        if (
          nextMode === 'listening' ||
          nextMode === 'busy_speaking' ||
          nextMode === 'busy_thinking' ||
          nextMode === 'suppressed'
        ) {
          this._mode = nextMode;
          if (typeof msg.suppressMs === 'number' && msg.suppressMs > 0) {
            this._suppressUntilSec = currentTime + msg.suppressMs / 1000;
          }
          if (typeof msg.bargeInDelayMs === 'number' && msg.bargeInDelayMs > 0) {
            this._bargeInReadySec = currentTime + msg.bargeInDelayMs / 1000;
          }
          if (nextMode !== 'listening') {
            this._onsetHits = 0;
          }
          if (nextMode === 'busy_speaking' || nextMode === 'busy_thinking' || nextMode === 'suppressed') {
            // Do not keep recording if host explicitly transitioned to busy/suppressed
            this._recording = false;
            this._recordingInterrupted = false;
            this._captureLength = 0;
            this._bargeInHits = 0;
          }
        }
      } else if (msg.type === 'flush') {
        if (this._recording) {
          this._emitUtteranceAndReset();
        }
      } else if (msg.type === 'reset') {
        this._resetState(Boolean(msg.resetNoiseModel));
      }
    };
  }

  _resetState(resetNoiseModel) {
    this._resamplePhase = 0;
    this._dcPrevX = 0;
    this._dcPrevY = 0;
    this._hopFifoLen = 0;
    this._prevAnalysisHalf.fill(0);
    this._synthOverlap.fill(0);
    this._preRollWritePos = 0;
    this._preRollFilled = 0;
    this._captureLength = 0;
    this._recording = false;
    this._recordingInterrupted = false;
    this._onsetHits = 0;
    this._bargeInHits = 0;
    this._activeSpeechHops = 0;
    this._smoothedSpeechProb = 0;
    this._hangoverFrames = 0;

    if (resetNoiseModel) {
      this._noisePower.fill(1e-5);
      this._minNoisePower.fill(1e-5);
      this._nextMinNoisePower.fill(1e-5);
      this._prevGain.fill(1);
      this._prevPostSnr.fill(1);
      this._frameCount = 0;
      this._minWindowCounter = 0;
      this._noiseFloorRms = 0.008;
    }
  }

  _appendToPreRoll(samples, count) {
    const ring = this._preRollRing;
    let pos = this._preRollWritePos;
    let filled = this._preRollFilled;
    for (let i = 0; i < count; i += 1) {
      ring[pos] = samples[i];
      pos += 1;
      if (pos >= PRE_ROLL_SAMPLES) pos = 0;
      if (filled < PRE_ROLL_SAMPLES) filled += 1;
    }
    this._preRollWritePos = pos;
    this._preRollFilled = filled;
  }

  _appendToCapture(samples, count) {
    const available = MAX_CAPTURE_SAMPLES - this._captureLength;
    const toCopy = count < available ? count : available;
    if (toCopy > 0) {
      this._capturePcm.set(samples.subarray(0, toCopy), this._captureLength);
      this._captureLength += toCopy;
    }
  }

  _seedCaptureFromPreRoll() {
    const filled = this._preRollFilled;
    if (filled <= 0) {
      this._captureLength = 0;
      return;
    }
    const ring = this._preRollRing;
    const dest = this._capturePcm;
    const writePos = this._preRollWritePos;

    if (filled < PRE_ROLL_SAMPLES) {
      dest.set(ring.subarray(0, filled), 0);
      this._captureLength = filled;
    } else {
      const tailLen = PRE_ROLL_SAMPLES - writePos;
      dest.set(ring.subarray(writePos), 0);
      if (writePos > 0) {
        dest.set(ring.subarray(0, writePos), tailLen);
      }
      this._captureLength = PRE_ROLL_SAMPLES;
    }

    this._preRollWritePos = 0;
    this._preRollFilled = 0;
  }

  _emitUtteranceAndReset() {
    const sampleCount = this._captureLength;
    const activeHops = this._activeSpeechHops;
    const interrupted = this._recordingInterrupted;

    this._recording = false;
    this._recordingInterrupted = false;
    this._captureLength = 0;
    this._preRollWritePos = 0;
    this._preRollFilled = 0;
    this._onsetHits = 0;
    this._bargeInHits = 0;
    this._activeSpeechHops = 0;

    // Require >= 220 ms of audio and >= 7 active 8 ms speech hops (~56 ms vocal energy)
    if (sampleCount < Math.floor(TARGET_SAMPLE_RATE * 0.22) || activeHops < 7) {
      this.port.postMessage({ type: 'utterance_discarded' });
      return;
    }

    // Copy exact active slice into a right-sized Transferable buffer (zero-copy postMessage)
    const out = new Int16Array(sampleCount);
    out.set(this._capturePcm.subarray(0, sampleCount));
    this._mode = 'suppressed';
    this.port.postMessage(
      {
        type: 'utterance_ready',
        pcmBuffer: out.buffer,
        sampleCount,
        activeSpeechHops: activeHops,
        interrupted,
      },
      [out.buffer],
    );
  }

  _processHop(newHop) {
    const strict = this._strictMode;

    // 1. Assemble 256-sample frame (prevHalf + newHop), compute RMS & ZCR, apply sqrt-Hann
    let sumSq = 0;
    let crossings = 0;
    let prevSample = this._prevAnalysisHalf[0];

    for (let i = 0; i < HOP_SIZE; i += 1) {
      const s = this._prevAnalysisHalf[i];
      sumSq += s * s;
      if ((s >= 0 && prevSample < 0) || (s < 0 && prevSample >= 0)) crossings += 1;
      prevSample = s;
      this._fftRe[i] = s * SQRT_HANN[i];
      this._fftIm[i] = 0;
    }
    for (let i = 0; i < HOP_SIZE; i += 1) {
      const s = newHop[i];
      sumSq += s * s;
      if ((s >= 0 && prevSample < 0) || (s < 0 && prevSample >= 0)) crossings += 1;
      prevSample = s;
      const idx = HOP_SIZE + i;
      this._fftRe[idx] = s * SQRT_HANN[idx];
      this._fftIm[idx] = 0;
    }
    this._prevAnalysisHalf.set(newHop);

    const frameRms = Math.sqrt(sumSq / FFT_SIZE);
    const frameZcr = crossings / FFT_SIZE;

    // 2. Forward FFT -> positive frequency power spectrum
    fftRadix2(this._fftRe, this._fftIm, false);

    let totalPower = 0;
    let speechPower = 0;
    let speechNoisePower = 0;
    let logMagSum = 0;
    let snrScratchIdx = 0;

    for (let k = 0; k < NUM_BINS; k += 1) {
      const p = this._fftRe[k] * this._fftRe[k] + this._fftIm[k] * this._fftIm[k];
      this._magSq[k] = p;
      totalPower += p;
    }

    // Bootstrap stationary noise model quickly during first 10 hops (~80 ms)
    if (this._frameCount < 10) {
      const weight = 1 / (this._frameCount + 1);
      for (let k = 0; k < NUM_BINS; k += 1) {
        const clampedInit = Math.max(1e-7, Math.min(this._magSq[k], 0.8));
        this._noisePower[k] =
          this._frameCount === 0
            ? clampedInit
            : this._noisePower[k] * (1 - weight) + clampedInit * weight;
        this._minNoisePower[k] = this._noisePower[k];
        this._nextMinNoisePower[k] = this._noisePower[k];
      }
    }

    // 3. Vocal-band SNR, top-formant SNR, spectral flatness (Wiener entropy), vocal-band ratio
    for (let k = SPEECH_BIN_MIN; k <= SPEECH_BIN_MAX; k += 1) {
      const p = this._magSq[k];
      const np = Math.max(this._noisePower[k], 1e-8);
      speechPower += p;
      speechNoisePower += np;
      logMagSum += Math.log(p + 1e-10);
      this._binSnrScratch[snrScratchIdx] = p / np;
      snrScratchIdx += 1;
    }

    const arithMean = speechPower / SPEECH_BIN_COUNT + 1e-10;
    const geoMean = Math.exp(logMagSum / SPEECH_BIN_COUNT);
    const spectralFlatness = clamp(geoMean / arithMean, 0, 1);

    this._binSnrScratch.sort();
    let topSnrSum = 0;
    for (let i = SPEECH_BIN_COUNT - TOP_FORMANT_BIN_COUNT; i < SPEECH_BIN_COUNT; i += 1) {
      topSnrSum += this._binSnrScratch[i];
    }
    const topSnrRatio = topSnrSum / TOP_FORMANT_BIN_COUNT;
    const meanSnrRatio = speechPower / Math.max(speechNoisePower, 1e-8);
    const meanSnrDb = 10 * Math.log10(Math.max(meanSnrRatio, 1e-4));
    const topSnrDb = 10 * Math.log10(Math.max(topSnrRatio, 1e-4));
    const effectiveSnrDb = meanSnrDb * 0.45 + topSnrDb * 0.55;
    const vocalBandRatio = speechPower / Math.max(totalPower, 1e-8);

    // 4. Probabilistic VAD fusion
    const snrMidpoint = strict ? 5.6 : 4.2;
    const snrScore = sigmoid((effectiveSnrDb - snrMidpoint) / 2.4);
    const tonalityScore = clamp((0.66 - spectralFlatness) / 0.48, 0, 1);
    const bandScore = clamp((vocalBandRatio - 0.3) / 0.46, 0, 1);
    const zcrValid = frameZcr >= 0.008 && frameZcr <= (strict ? 0.27 : 0.33);
    const zcrScore = zcrValid ? 1.0 : 0.22;
    const minSpeechRms = strict ? 0.0095 : 0.0065;
    const energyScore = frameRms >= minSpeechRms ? 1.0 : clamp(frameRms / minSpeechRms, 0, 1);

    let frameProb =
      (snrScore * 0.6 + tonalityScore * 0.24 + bandScore * 0.16) * zcrScore * energyScore;
    if (effectiveSnrDb < (strict ? 3.2 : 2.5)) {
      frameProb *= 0.15;
    }
    if (spectralFlatness > 0.62) {
      frameProb *= 0.32;
    }
    frameProb = clamp(frameProb, 0, 1);

    if (frameProb > this._smoothedSpeechProb) {
      this._smoothedSpeechProb = this._smoothedSpeechProb * 0.4 + frameProb * 0.6;
    } else {
      this._smoothedSpeechProb = this._smoothedSpeechProb * 0.8 + frameProb * 0.2;
    }

    const activeThreshold = strict ? 0.56 : 0.46;
    if (this._smoothedSpeechProb >= activeThreshold) {
      this._hangoverFrames = strict ? 8 : 11; // ~64..88 ms hangover
    } else if (this._hangoverFrames > 0) {
      this._hangoverFrames -= 1;
    }

    const isSpeech = this._smoothedSpeechProb >= activeThreshold || this._hangoverFrames > 0;

    // 5. Minimum-Statistics + Soft-Decision Stationary Noise Update
    this._minWindowCounter += 1;
    const resetMinWindow = this._minWindowCounter >= 180; // ~1.44 s sliding minimum
    if (resetMinWindow) this._minWindowCounter = 0;

    let totalNoisePower = 0;
    if (this._frameCount >= 10) {
      const pSpeech = this._smoothedSpeechProb;
      for (let k = 0; k < NUM_BINS; k += 1) {
        const y2 = this._magSq[k];
        if (y2 < this._minNoisePower[k]) this._minNoisePower[k] = y2;
        if (y2 < this._nextMinNoisePower[k]) this._nextMinNoisePower[k] = y2;

        const prevN = this._noisePower[k];
        if (y2 < prevN * 1.15) {
          this._noisePower[k] = prevN * 0.86 + y2 * 0.14;
        } else {
          const alphaNoise = (1 - pSpeech) * 0.065 + (pSpeech < 0.25 ? 0.015 : 0.0012);
          let updated = prevN * (1 - alphaNoise) + y2 * alphaNoise;
          if (pSpeech > 0.5) {
            updated = Math.min(updated, prevN * 1.015);
          }
          this._noisePower[k] = Math.max(1e-8, updated);
        }

        if (resetMinWindow) {
          const minAnchor = Math.max(1e-8, this._minNoisePower[k] * 1.45);
          if (this._noisePower[k] > minAnchor * 1.8 && pSpeech < 0.45) {
            this._noisePower[k] = this._noisePower[k] * 0.65 + minAnchor * 0.35;
          }
          this._minNoisePower[k] = this._nextMinNoisePower[k];
          this._nextMinNoisePower[k] = y2;
        }
        totalNoisePower += this._noisePower[k];
      }
    } else {
      for (let k = 0; k < NUM_BINS; k += 1) {
        totalNoisePower += this._noisePower[k];
      }
    }

    const estNoiseRms = Math.sqrt((totalNoisePower * 2) / (FFT_SIZE * FFT_SIZE));
    if (!isSpeech && estNoiseRms > 0) {
      this._noiseFloorRms = this._noiseFloorRms * 0.92 + estNoiseRms * 0.08;
    }

    // 6. Decision-Directed Wiener Spectral Noise Suppression
    const alphaDd = 0.9;
    const oversubtraction = strict ? 1.65 : 1.32;
    const minGainFloor = strict ? 0.045 : 0.075;
    const presenceBoost =
      0.25 + 0.75 * Math.max(this._smoothedSpeechProb, this._hangoverFrames > 0 ? 0.65 : 0);

    for (let k = 0; k < NUM_BINS; k += 1) {
      const np = Math.max(this._noisePower[k], 1e-8);
      const postSnr = clamp(this._magSq[k] / np, 0, 200);
      const priorSnr =
        alphaDd * (this._prevGain[k] * this._prevGain[k] * this._prevPostSnr[k]) +
        (1 - alphaDd) * Math.max(postSnr - 1, 0);
      const effPrior = (priorSnr * presenceBoost) / oversubtraction;
      let g = effPrior / (1 + effPrior);
      if (k < SPEECH_BIN_MIN || k > SPEECH_BIN_MAX + 4) {
        g *= 0.25;
      }
      g = clamp(g, minGainFloor, 1.0);
      this._gain[k] = g;
      this._prevGain[k] = g;
      this._prevPostSnr[k] = postSnr;
    }

    // 3-bin spectral gain smoothing prevents narrowband musical noise
    this._smoothGain[0] = this._gain[0];
    this._smoothGain[NUM_BINS - 1] = this._gain[NUM_BINS - 1];
    for (let k = 1; k < NUM_BINS - 1; k += 1) {
      this._smoothGain[k] =
        this._gain[k - 1] * 0.2 + this._gain[k] * 0.6 + this._gain[k + 1] * 0.2;
    }

    this._fftRe[0] *= this._smoothGain[0];
    this._fftIm[0] *= this._smoothGain[0];
    const nyquist = FFT_SIZE / 2;
    this._fftRe[nyquist] *= this._smoothGain[nyquist];
    this._fftIm[nyquist] *= this._smoothGain[nyquist];
    for (let k = 1; k < nyquist; k += 1) {
      const g = this._smoothGain[k];
      this._fftRe[k] *= g;
      this._fftIm[k] *= g;
      const mirror = FFT_SIZE - k;
      this._fftRe[mirror] *= g;
      this._fftIm[mirror] *= g;
    }

    // 7. Inverse FFT + sqrt-Hann synthesis + 50% overlap-add
    fftRadix2(this._fftRe, this._fftIm, true);
    let outSumSq = 0;
    for (let i = 0; i < HOP_SIZE; i += 1) {
      const sample = this._synthOverlap[i] + this._fftRe[i] * SQRT_HANN[i];
      const clamped = clamp(sample, -1, 1);
      outSumSq += clamped * clamped;
      this._denoisedHop[i] =
        clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
      this._synthOverlap[i] = this._fftRe[HOP_SIZE + i] * SQRT_HANN[HOP_SIZE + i];
    }
    const denoisedRms = Math.sqrt(outSumSq / HOP_SIZE);
    this._frameCount += 1;

    // Throttled 25 Hz audio-level telemetry to main thread
    const nowSec = currentTime;
    if (nowSec - this._lastLevelPostSec >= 0.04) {
      this._lastLevelPostSec = nowSec;
      const level = Math.min(
        1,
        Math.max(denoisedRms * 10.5, isSpeech ? this._smoothedSpeechProb * 0.55 : 0),
      );
      this.port.postMessage({
        type: 'level',
        level,
        speechProbability: this._smoothedSpeechProb,
        isSpeech,
      });
    }

    // 8. Dedicated-Thread State Machine (Zero Main-Thread Jitter for Barge-In & Speech Detection)
    const speechLikeSpectral =
      zcrValid && vocalBandRatio >= (strict ? 0.52 : 0.42) && spectralFlatness <= 0.62;

    // 8A. ACTIVE RECORDING STATE
    if (this._recording) {
      this._appendToCapture(this._denoisedHop, HOP_SIZE);

      const continueThreshold = strict
        ? Math.max(0.013, Math.min(0.028, this._noiseFloorRms * 2.2))
        : Math.max(0.01, Math.min(0.024, this._noiseFloorRms * 1.95));

      const stillSpeaking =
        isSpeech ||
        (this._smoothedSpeechProb >= (strict ? 0.36 : 0.28) &&
          denoisedRms > continueThreshold &&
          speechLikeSpectral);

      if (stillSpeaking) {
        this._lastSpeechSec = nowSec;
        this._activeSpeechHops += 1;
      }

      const silenceSec = nowSec - this._lastSpeechSec;
      const totalSec = nowSec - this._utteranceStartSec;
      const silenceLimitSec = totalSec < 2.2 ? 0.36 : 0.45;

      if (
        (silenceSec >= silenceLimitSec && totalSec >= 0.26) ||
        totalSec >= 17.5 ||
        this._captureLength >= MAX_CAPTURE_SAMPLES - HOP_SIZE * 2
      ) {
        this._emitUtteranceAndReset();
      }
      return;
    }

    // 8B. INSTANT LIVE BARGE-IN while LEXUS is speaking or thinking (8 ms hop resolution!)
    if (this._mode === 'busy_speaking' || this._mode === 'busy_thinking') {
      this._appendToPreRoll(this._denoisedHop, HOP_SIZE);

      if (nowSec < this._bargeInReadySec) {
        this._bargeInHits = 0;
        return;
      }

      const isSpeakingNow = this._mode === 'busy_speaking';
      const rmsThreshold = isSpeakingNow
        ? strict
          ? 0.048
          : 0.04
        : Math.max(strict ? 0.026 : 0.02, this._noiseFloorRms * (strict ? 3.2 : 2.8));
      // 8 ms hops: 7-8 hops ≈ 56-64 ms while speaking, 4-5 hops ≈ 32-40 ms while thinking!
      const requiredHits = isSpeakingNow ? (strict ? 8 : 7) : strict ? 5 : 4;
      const effectiveRms = Math.max(frameRms, denoisedRms * 1.15);

      const bargeInSpeech =
        this._smoothedSpeechProb >= (strict ? 0.6 : 0.48) &&
        effectiveSnrDb >= (strict ? 4.8 : 3.4) &&
        effectiveRms > rmsThreshold &&
        speechLikeSpectral;

      if (bargeInSpeech) {
        this._bargeInHits += effectiveRms > rmsThreshold * 1.6 ? 2 : 1;
        if (this._bargeInHits >= requiredHits) {
          this._seedCaptureFromPreRoll();
          this._recording = true;
          this._recordingInterrupted = true;
          this._mode = 'listening';
          this._onsetHits = 0;
          this._bargeInHits = 0;
          this._activeSpeechHops = 7;
          this._utteranceStartSec = nowSec;
          this._lastSpeechSec = nowSec;
          this.port.postMessage({
            type: 'barge_in',
            speechProbability: this._smoothedSpeechProb,
            snrDb: effectiveSnrDb,
            rms: effectiveRms,
          });
        }
      } else {
        this._bargeInHits = Math.max(0, this._bargeInHits - 1);
      }
      return;
    }

    // 8C. SUPPRESSED STATE (transcribing or brief post-TTS cooldown)
    if (this._mode === 'suppressed' || nowSec < this._suppressUntilSec) {
      this._appendToPreRoll(this._denoisedHop, HOP_SIZE);
      this._onsetHits = 0;
      return;
    }

    // 8D. CONTINUOUS LISTENING STATE (8 ms hop resolution -> ~24-32 ms onset!)
    this._appendToPreRoll(this._denoisedHop, HOP_SIZE);

    const onsetThreshold = strict
      ? Math.max(0.019, Math.min(0.04, this._noiseFloorRms * 3.0))
      : Math.max(0.015, Math.min(0.034, this._noiseFloorRms * 2.6));
    const requiredOnsetHits = strict ? 4 : 3;

    const strongVadOnset =
      this._smoothedSpeechProb >= (strict ? 0.56 : 0.46) &&
      effectiveSnrDb >= (strict ? 4.2 : 2.9) &&
      denoisedRms >= (strict ? 0.0095 : 0.007);
    const spectralOnset =
      this._smoothedSpeechProb >= (strict ? 0.42 : 0.32) &&
      Math.max(frameRms, denoisedRms) > onsetThreshold &&
      speechLikeSpectral;

    if (strongVadOnset || spectralOnset) {
      this._onsetHits +=
        this._smoothedSpeechProb > 0.78 || denoisedRms > onsetThreshold * 1.65 ? 2 : 1;
      if (this._onsetHits >= requiredOnsetHits) {
        this._seedCaptureFromPreRoll();
        this._recording = true;
        this._recordingInterrupted = false;
        this._onsetHits = 0;
        this._bargeInHits = 0;
        this._activeSpeechHops = requiredOnsetHits;
        this._utteranceStartSec = nowSec;
        this._lastSpeechSec = nowSec;
        this.port.postMessage({
          type: 'speech_start',
          speechProbability: this._smoothedSpeechProb,
          snrDb: effectiveSnrDb,
        });
      }
    } else {
      this._onsetHits = Math.max(0, this._onsetHits - 1);
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;

    const channel = input[0];
    const len = channel.length;
    const step = sampleRate / TARGET_SAMPLE_RATE;
    let phase = this._resamplePhase;
    let xPrev = this._dcPrevX;
    let yPrev = this._dcPrevY;

    // Resample 128-sample Web Audio quantum directly into 16 kHz hop FIFO
    while (phase < len) {
      const idx = Math.floor(phase);
      const frac = phase - idx;
      const s0 = channel[idx];
      const s1 = idx + 1 < len ? channel[idx + 1] : s0;
      const x = s0 + (s1 - s0) * frac;
      const y = x - xPrev + 0.992 * yPrev;
      xPrev = x;
      yPrev = y;

      this._hopFifo[this._hopFifoLen] = y;
      this._hopFifoLen += 1;
      phase += step;

      if (this._hopFifoLen >= HOP_SIZE) {
        this._processHop(this._hopFifo.subarray(0, HOP_SIZE));
        const rem = this._hopFifoLen - HOP_SIZE;
        if (rem > 0) {
          this._hopFifo.copyWithin(0, HOP_SIZE, this._hopFifoLen);
        }
        this._hopFifoLen = rem;
      }
    }

    this._resamplePhase = phase - len;
    this._dcPrevX = xPrev;
    this._dcPrevY = yPrev;
    return true;
  }
}

registerProcessor('lexus-voice-worklet', LexusVoiceWorkletProcessor);
