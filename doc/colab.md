# Colab setup

## Run the fit demo

1. Open [fit_demo.ipynb](../io_fit/experiments/sigmoid_fit/fit_demo.ipynb) in VS Code and select a Colab GPU kernel.
2. Upload `colab_project.zip` from the repository root to the Colab runtime's `/content` folder.
3. Run the notebook from top to bottom. **Prepare the project** unpacks the ZIP. **Fit the predictor** opens the default live chart and starts training.

For the chart settings, see [Live Plotly charts in notebooks](live_plot.md).

## Build the project ZIP

If you need a ZIP, run this command at the repository root to package the checked-out commit.

```sh
git archive --format=zip -o colab_project.zip HEAD
```

## Run the plotting benchmark

Open [colab_live_plot.ipynb](../dev_scratch/colab_live_plot.ipynb) in VS Code with a Colab GPU kernel. Upload `dev_scratch/colab_live_plot.zip` to `/content`. Restart the Python kernel if it loaded a previous ZIP, then choose **Run All**.

The notebook checks that chart redraws continue past 500 sends and compares fit times with plotting off, previous Plotly, and updated Plotly. On a local kernel, run **Check 1,000 live updates** on its own with the repository open in VS Code.
