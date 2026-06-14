
Old way was RSSI — one signal-strength number per packet, basically useless, jumps around if someone opens a door. CSI is the upgrade: a full complex value per subcarrier per antenna (90 numbers/packet on the classic Intel 5300 card, 3 antennas and 30 subcarriers per antenna). The nice part is it's physically meaningful — phase across antennas = what angle the signal came from, phase across subcarriers = how long it took. So you can actually get direction + distance.

Annoying part: multipath. Signal bounces off everything, you get a pile of copies, and only the direct one tells you where the device is. Rejecting the rest is the whole game.

SpotFi (geometry): It uses geometry to estimate angle-of-arrival of the direct path at a couple APs and then triangulate. Pulls it off with only 3 antennas by treating subcarriers as fake extra antennas. ~40cm median, no training needed.
DeepFi (fingerprinting): It does not use geometry. Every spot has a unique CSI signature from its multipath, so survey the room, train a neural netwrk, match at runtime. First deep-learning CSI system. 
Ma survey: The map of the field. Useful for the pipeline framing (clean CSI → model-based or learning-based → application) and for naming all the hardware gremlins that corrupt CSI.

RSSI→CSI is obviously right. The two ways to do it are a real tradeoff, not a winner: geometry generalizes but is slow and fiddly, fingerprinting is accurate + dead simple to deploy but the model is trapped in the room it learned. Treating CSI as an image is why all the deep-learning stuff ported over so easily.

where it dies on a drone

I think these methods all assume the thing you're tracking is slow or stationary and a drone is neither.

- A drone moves fast enough that by the time you've collected enough packets for a good estimate, it's already somewhere else.
- The worst-case errors in these systems can be several meters. 
- Fingerprinting needs you to survey every possible position in advance. You can't really do that for a drone flying through 3D space, and the drone's own body and spinning props change the signal too.
- Most of these systems only work in 2D. Drones obviously need altitude.


`main.py` tries the simplest possible version of the fingerprinting idea: take each sample from the Widar 3.0 BVP dataset, boil it down to a handful of basic stats (mean, spread, min, max, a few percentiles), and feed that to a random forest to guess which of 5 locations the person was standing at.

Grabbed the BVP release from IEEE Dataport (~43,700 files). The location label is baked into each filename, so loading is straightforward. Ran on one recording session (7,498 samples):

```
python main.py --data ./BVP/20181109-VS

[accuracy] 0.351   (chance ~ 0.200)

[confusion matrix] rows=true, cols=pred
[[119  69 127  82  53]
 [ 47 213  59  42  89]
 [ 98  66 154  75  57]
 [ 59  31  80 186  94]
 [ 58 111  67  96 118]]
```

Also ran on just one user (3,000 samples) and got 33% — roughly the same.

what I take from it

35% accuracy where random guessing would give 20% — so it's picking up on something, but not much. Some locations are easier to tell apart than others: location 2 gets predicted right almost half the time, while locations 1 and 5 are basically a coin flip. That makes sense — certain spots probably have a more distinctive signal signature because of where they sit relative to the walls and the receiver, while others are too similar for these crude stats to tell apart.

the drone question — static collector vs a moving/tilting/vibrating one

Widar's receivers are bolted to a table, and I think a lot of things quietly depend on that.

- If the drone is tilting and rotating all the time, the antennas are never pointing the same way. I'd imagine any method that needs to know the antenna orientation would struggle unless you're also tracking the drone's attitude somehow.
- I think a lot of these systems rely on the background signal from walls and furniture being constant so you can subtract it out. But if the drone is moving, that background isn't constant anymore — your own motion is changing every reflection path.
- The propellers would vibrate the whole frame, which I'd guess introduces noise into the phase measurements. Phase seems to be one of the main things these methods care about, so that could be a real problem.

I think the basic issue is that a static collector gives you a fixed frame of reference, and a drone doesn't. The signal probably depends on the drone's own orientation and vibration, not just where it is, and I don't think any of these methods are set up to deal with that.