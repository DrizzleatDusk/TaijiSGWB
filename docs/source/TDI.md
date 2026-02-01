# TDI

Time delay interferometry combines time delayed intermediate $\eta$ variables to cancel laser phase noise.
Formally speaking, it is constructed as follows:

$$
\Delta = \sum_{ij}\mathcal{P}_{ij}\eta_{ij},
$$ (label)

where $\mathcal{P}_{ij}$ is a polynominal of delay operator $\mathcal{D}_{ij}$.

```{note}
We work on $\eta$ and do NOT intend to complexity at a lower level now.
```

`DelayPolynominal` is initialized with a list consists of tuples representing the polynominal.
For example,

```python
[(1., []), (-1., ["12", "21"]), (3., ["13", "32", "21"])]
```

means

$$
1 - \mathcal{D}_{12}\mathcal{D}_{21} + 3\mathcal{D}_{13}\mathcal{D}_{32}\mathcal{D}_{21}.
$$

This class provide algebraic operations of polynomials by overloading operators. 
Besides, there is a method calculating the corresponding multiplier in frequency domain.

`TDI` is constructed by a `dict` where each item is a `DelayPolynomial`.
