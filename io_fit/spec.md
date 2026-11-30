# Input–output prediction specification

## 1. Definitions

| Term | Definition |
| --- | --- |
| Input $x$ | The quantities that specify a prediction sample, such as input activity levels or features of an oscillatory drive. |
| Primary parameters $s$ | Parameters that specify the model configuration for a sample. |
| Derived parameters $d$ | Internal parameters determined by $s$ or sampled from a distribution given $s$. A draw of $d$ specifies a model realization. |
| Signal | A time-dependent input $u(t)$ supplied to the simulator or output $v(t)$ produced by it. |
| Reference output $y$ | The target quantity obtained from the Model, directly or by measuring its response. |
| Simulation | Obtaining a reference output by evaluating or running the Model and applying any required measurement. |
| Prediction | Estimating a reference quantity as a point prediction $\hat y$ or estimating its conditional distribution. |

## 2. Input–output relations

### 2.1. Reference response

For a specified realization, the reference relation is

$$
y = F(x,s,d).
$$

With deterministic derived parameters $d=d(s)$, this reduces to a function of $(x,s)$. A toy function can supply $y$ directly. For a time-dependent model, $U$ maps the sample input to a simulator input signal, $M$ generates the output signal, and a measurement $Q$ produces the reference quantity.

$$
u = U(x), \qquad v = M(u,s,d), \qquad y = Q(u,v).
$$

For example, $x$ can specify the amplitude of a sinusoidal drive, while $y$ measures the mean activity or oscillation amplitude of the simulated response. A full time-series experiment can use the signals themselves as input and output, with $x=u$ and $y=v$.

### 2.2. Realizations and prediction targets

If the derived parameters are random, write $D \sim P_D(\cdot \mid s)$ and $Y=F(x,s,D)$. A predictor given only $(x,s)$ targets the distribution $P_Y(\cdot \mid x,s)$ across realizations or a property of that distribution, such as its mean or a quantile. The predictor can use a specified or estimated distribution for $D$, or estimate its effect on $Y$ from repeated simulations. An experiment can also provide $d$ and target the response of that particular realization.

A point predictor $G$ returns an estimate $\hat y$. A probabilistic predictor returns a conditional distribution $\widehat P_Y$.

$$
\begin{aligned}
\hat y &= G(x,s), \\
\widehat P_Y(\cdot \mid x,s) &\approx P_Y(\cdot \mid x,s).
\end{aligned}
$$

For a specified realization, the prediction also conditions on $d$. A point prediction may estimate a deterministic response or a summary of a random response.

## 3. Purpose and scope

The first priority of the playground is to compare numerical predictors on the same neuron population model. The second is to reuse prediction methods across model families, moving from toy functions to more expensive simulators.

The initial scope is point prediction of summary quantities such as mean activity and oscillation amplitude. Full time-series predictions and probabilistic outputs are extensions.

## 4. High-level entities

### 4.1. Model

The Model defines the reference response. Model families include explicit functions, Wilson–Cowan rate models, spiking networks of leaky integrate-and-fire units, and detailed biophysical models simulated in NEURON. A time-dependent Model provides signals and can provide measurements for the Experiment to use. [Existing rate models](../rate_model/)

### 4.2. IOPredictor

The IOPredictor implements the approximation for the inputs, available parameters, and target defined by the Experiment. It can use a model-derived approximation, a fitted regression formula, or a learned mapping such as a neural network. Neural density estimators are one option for probabilistic prediction. Autoregressive methods and SINDy are examples for full time series.

The Model and IOPredictor are loosely coupled through the prediction problem and its data. Predictors can use model-specific information where their method calls for it and choose their own numerical or learning libraries, such as NumPy, SciPy, scikit-learn, or PyTorch. [Static response predictors](../experiments/resp_static/predictors/) · [Oscillatory response predictor](../experiments/osc_transfer/transfer_mat.demo.py)

### 4.3. Experiment

The Experiment specifies the Model, the samples and parameters available to each predictor, the reference quantity and its measurement, and the evaluation criteria. It coordinates reference simulations and predictor construction or fitting. It compares predictions against reference outputs on a common set of evaluation samples.

The Experiment owns simulation results. It can keep results in memory for inexpensive runs or retain them for reuse when simulation cost limits the number of runs. An Experiment that delegates simulations to a remote scheduler such as Slurm can resume from the completed results.

## 5. Shared data representation

Inputs, reference outputs, and predictions use xarray. Named dimensions and coordinates identify samples and quantities and, for signals, represent time. Point predictions and their reference targets use compatible labels so the Experiment can compare corresponding values.

## 6. First reference experiment

Fit a simple predictor to a toy function with one scalar input and one scalar output. Evaluate it on held-out inputs and plot the fitted curve with the held-out reference points.
