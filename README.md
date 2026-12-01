# Reconstructing the Stochastic GW Background in TDC II Datasets

This repository contains my pipeline for SGWB identification in the Taiji Data Challenge 2 (TDC II) dataset. 
It is packaged for ease of use and sharing.

You can install the package directly from the repository:

```shell
pip install .
```

By default, the installation does not include any MCMC sampler.
Version 0.1.0 work with [`Eryn`](https://github.com/mikekatz04/Eryn) and includes examples for unequal-arm datasets. Now, I have replaced it with an experimental [`TaijiSampler`](https://github.com/DrizzleatDusk/TaijiSampler) aimed at larger-scale sampling on clusters.
The `examples` directory contains code showing how I process 2_8 equal-arm datasets.

## Next steps

- Improve the acceptance rate of the sampling algorithm.
- Refactor the code for waveform generation and detector response.