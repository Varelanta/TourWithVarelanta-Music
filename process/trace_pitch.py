"""Trace a hummed take. Run with Python, NumPy, SciPy and SoundFile."""
from pathlib import Path
import argparse

import numpy as np
import soundfile as sf
from scipy import signal, fft


def pitch(file):
    x,s=sf.read(file,dtype='float32',always_2d=True)
    x=signal.resample_poly(x.mean(1),8000,s)
    x=signal.sosfilt(signal.butter(3,[87,1000],fs=8000,btype='bandpass',output='sos'),x).astype('f')
    w=np.hanning(400).astype('f')
    a=np.lib.stride_tricks.sliding_window_view(np.pad(x,200),400)[::80]*w
    r=fft.irfft(abs(fft.rfft(a,800))**2)[:,:101]
    rms=np.sqrt(abs(r[:,0])/150)
    r/=r[:,:1]+1e-10
    r/=np.correlate(w,w,'full')[399:500]/(w@w)
    l=np.arange(20,96)
    v=r[:,l]
    peak=(v>=r[:,l-1])&(v>r[:,l+1])
    score=np.where(peak,v-.0013*l,-2)
    score=np.c_[score,np.full(len(a),.39)]
    cost=np.minimum(1.3,5*abs(np.log2(l[:,None]/l)))
    cost=np.pad(cost,1,constant_values=.58)[1:,1:]
    cost[-1,-1]=0
    prev=score[0]
    back=[]
    for row in score[1:]:
        d=prev[:,None]-cost
        back.append(d.argmax(0))
        prev=d.max(0)+row
    ids=[prev.argmax()]
    for b in back[::-1]:ids.append(b[ids[-1]])
    k=np.array(ids[::-1])+20
    i=np.arange(len(k))
    q=r[i,k]
    # Do not interpolate silence as a pitch. Limit a fractional-lag correction
    # to the interval around the selected autocorrelation peak.
    voiced = (k != 96) & (q >= .49) & (rms >= .0025)
    curvature = np.maximum(.001, 2 * q - r[i, k+1] - r[i, k-1])
    shift = .5 * (r[i, k+1] - r[i, k-1]) / curvature
    lag = k + np.clip(shift, -.5, .5)
    m = np.zeros(len(k), dtype=float)
    m[voiced] = 69 + 12 * np.log2(8000 / lag[voiced] / 440)
    return m,q,rms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "humm/001-wind.wav")
    args = parser.parse_args()
    m, confidence, rms = pitch(args.take)
    print("start_s  tracked_frames  median_confidence")
    for i in range(0, len(m), 1500):
        pitched = m[i:i + 1500] > 0
        q = confidence[i:i + 1500][pitched]
        print(f"{i / 100:7.2f}  {len(q):14d}  {float(np.median(q)) if len(q) else 0:.3f}")
