# Noise
 
We list the PSD of raw noise and TDI channels.
The former is implemented in `detector.noise`.

## Noise profile

### Test-mass acceleration noise

 Originating from test-mass motion away from its nominal position.

$$
A^2
\left[1 + \left(\frac{0.4\,\text{mHz}}{f}\right)^2 \right]
\left[1 + \left(\frac{f}{8\,\text{mHz}} \right)^4 \right]
\left(\frac1{2\pi fc}\right)^2,
$$

where $A=3\times10^{-15}\;\mathrm{m}/\mathrm{s}^2/\sqrt{\mathrm{Hz}}$.

### Read-out/Optical metrology noise

The overall noises that come from the optical metrology system. 
This an umbrella term for all noises releated to test mass position readout: phasemeter noise, photodiode noise, shot noise...

$$
    A^2
    \left[1 + \left(\frac{2\,\text{mHz}}{f}\right)^4 \right]
    \left(\frac{2\pi f}{c}\right)^2,
$$

where $A=8\times10^{-12}\;\mathrm{m}/\sqrt{\mathrm{Hz}}$.

### Laser noise

Frequency fluctuations of free-running laser. 
Primary target to be canceled by TDI algorithm.

$$
A^2 / f_0^2,
$$

where $A=30\;\sqrt{\mathrm{Hz}}$, $f_0=281.6\;\text{THz}$.

### Clock noise

placeholder

### Optical-bench displacement noise

$$
A^2\left(\frac f{f_0}\right)^2,
$$

where $A=1\times10^{-2}\;\sqrt{\mathrm{Hz}}$.

### Backlink noise
During the transmission of laser between adjacent optical benches using optical fibres, the beams pick up this kind of noises.

$$
A^2 \left(\frac{2\pi f}{c}\right)^2 \left[1 + \left(\frac{2\,\text{mHz}}{f}\right)^4 \right],
$$

where $A=3\times10^{-12}\;\mathrm{m}/\sqrt{\mathrm{Hz}}$.

### Optical path noise

Vanished in TDC2?

### Ranging noise

Caused by imperfection of pseudo-ranging measurements.


### Modulation noise

Mismatch of the modulation sidebands
