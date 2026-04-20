# Bridge MS

**Bridge MS** is a powerful software tool designed for GCMS data analysis. Its primary aim is to *bridge* the gap between the need for large-scale automation and processing of huge datasets, while retaining the capacity to perform high-quality, in-depth analysis of individual samples. 

While designed with volatiles in mind, Bridge MS is highly flexible and can be parameterized to handle other classes of compounds as well.

It is built around two main pillars:
1. **User-Friendly Interface**: An interactive viewer that allows for easy navigation, visualization, and manual analysis of individual GCMS samples.
2. **Powerful Processing Pipeline**: A modular data processing pipeline that can be customized to handle various experimental setups.

Bridge MS is designed and developed by Omer Nevo. It is largly vibe coded by Gemini 3.1 on Google Antigravity.

## Features

- **Robust Pre-processing**: Includes capabilities for data compression, baseline noise reduction, column bleed correction, and automated removal of common GCMS contaminants (like water, nitrogen, oxygen, argon, and CO2).
- **Advanced Deconvolution**: Extracts pure compound spectra from complex co-eluting peaks using Multivariate Curve Resolution (MCR-ALS).
- **Compound Identification**: Matches deconvoluted spectra against reference mass spectral libraries (like MoNA) using a rapid sparse matrix-based cosine similarity calculation. It effectively applies dynamic Retention Index (RI) tolerance windows and reverse-score masking.
- **Batch Analysis**: Apply your customized analytical pipeline to multiple samples simultaneously.

## Documentation

For an in-depth understanding of how to configure the pipeline, adjust variables, and understand the core algorithms, please refer to the **[Bridge MS User Manual](MANUAL.md)**.

## Installation

Ensure you have Python installed. Then, install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the App

To start the interactive viewer:

```bash
streamlit run app.py
```

This will automatically open the application in your default web browser at `http://localhost:8501`.
