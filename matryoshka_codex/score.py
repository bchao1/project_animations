"""An original score for felt keys, plucked wood, and small bells."""

from pathlib import Path
import wave

import numpy as np

SR = 48000
GROWTH = tuple(5 + .5 * i for i in range(11))
GARDEN = tuple(14.75 + .25 * i for i in range(11))
END = 20.5


def build(path: Path):
    buffer = np.zeros((round(END * SR), 2))

    def tone(at, note, level, decay=.32, pan=0, bell=False):
        if abs(at*4 - round(at*4)) > 1e-7:
            raise ValueError(f'{at} is off the eighth-note grid')
        start = round(at*SR)
        t = np.arange(min(len(buffer)-start, round(decay*8*SR))) / SR
        hz = 440 * 2 ** ((note-69)/12)
        w = 2*np.pi*hz*t
        partials = ((1,1), (2.46,.34), (3.91,.09)) if bell else ((1,1),(2,.18),(3,.067))
        signal = sum(a*np.cos(k*w)*np.exp(-t*k**.64/decay) for k,a in partials)
        signal *= level*np.minimum(t/.013,1)
        buffer[start:start+len(t)] += signal[:,None]*np.sqrt([(1-pan)/2,(1+pan)/2])

    motif = [69,72,76,79,76,74,72,67]
    for i, note in enumerate([69,72,76,74,72,67,64,67]):
        tone(.5 + i*.5,note,.10,.46, -.21 if i%2 else .15, bell=True)
    for i in range(19):
        at = 4.75 + i*.5
        tone(at,motif[i%8]+(2 if 8<=i<16 else 0),.13,.34,.15)
        if i%4==0:
            tone(at,[45,41,48,43,40][i//4],.17,.7,-.3)
    for i, at in enumerate(GROWTH):
        tone(at,81-i*.5,.035,.085,-.2, bell=True)
        tone(at,48-i*.3,.027,.05,.26)
    for i, note in enumerate((76,79,84,86,88,84,81,79,76,72,71)):
        tone(GARDEN[i],note,.076,.29,(i-5)*.10, bell=True)
    for at,note in ((17.5,76),(18,68),(18.25,71)):
        tone(at,note,.11,.30,.18)
    for note,level in ((45,.22),(52,.13),(57,.14),(60,.13),(64,.10),(69,.10)):
        tone(18.5,note,level,.62,.1*(note%4)-.15,bell=(note==69))

    dry=buffer.copy()
    # A short stereo room. Delay taps are reflections, with no new note attacks.
    for delay,level in ((.061,.20),(.119,.14),(.197,.11),(.277,.075),(.379,.041)):
        k=round(delay*SR)
        buffer[k:] += level*dry[:-k,::-1]
    t=np.arange(len(buffer))/SR
    fade=np.clip((t-19.25)/1.25,0,1)
    buffer *= (.5+.5*np.cos(np.pi*fade))[:,None]
    buffer *= .84/np.abs(buffer).max()
    with wave.open(str(path),'wb') as wav:
        wav.setparams((2,2,SR,0,'NONE','not compressed'))
        wav.writeframes(np.round(32767*buffer).astype('<i2').tobytes())
