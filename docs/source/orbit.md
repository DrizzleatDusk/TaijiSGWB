# Orbit

Functions related to orbit.
For example, calculating light travel time, positions of SC...

```{attention}
At present, only support time in TCB frame. We may need to add TPS, THE.
```

## Analytic equal arm

`EqualArmOrbit` is the following analytic orbit:

$$
\begin{aligned}
x_n &= a\cos\alpha + ae\left[\sin\alpha\cos\alpha\sin\beta_n - (1+\sin^2\alpha)\cos\beta_n\right] \\
y_n &= a\sin\alpha + ae\left[\sin\alpha\cos\alpha\cos\beta_n - (1+\cos^2\alpha)\sin\beta_n\right] \\
z_n &= -\sqrt3 ae \cos(\alpha - \beta_n)
\end{aligned}
$$

The phases are

$$
\alpha(t)=2\pi\frac{t}{1\,\mathrm{year}}+\alpha_0,\quad \beta_n = \frac{2\pi}{3}(n-1)+\beta_0.
$$

$\alpha_0=1.403,\,\beta_0=4.543$ define the initial conditions. 
The parameter $a$ is equal to $1$ AU. 
The orbital eccentricity is conmputed based on the armlength: $e=L/(2a\sqrt3)$.

## Interpolation orbit

`InterpolationOrbit` serves to construct TDC II orbit with the released *.h5* file.
We adopt a piecewise cubic interpolation.

