# Bridge MS User Manual

## General Purpose
Bridge MS is a software for GCMS data analysis. Its aim is to BRIDGE the gap between the need for large-scale automation and processing of large datasets, while retaining the capacity to perform high-quality, in-depth analysis of individual samples. It is designed with volatiles in mind, but is flexible and can be parameterized to handle other classes of compounds as well.

It is built around two main pillars:
1. A user-friendly interface that allows for easy navigation and analysis of individual samples.
2. A flexible and powerful data processing pipeline that can be customized to handle different experimental setups.

Bridge MS is designed and developed by Omer Nevo. It is largly vibe coded by Gemini 3.1 on Google Antigravity.

## Pipeline
The pipeline is the key to the flexibility of Bridge MS. It is a modular system that can be customized to handle different experimental setups. It is built around a logical series of actions that apply either to both visualizer (1) and analyzer (2), or only to the latter. The pipeline is automatically applied to the sample when loaded or when values change when the user hits "refresh".

### 1. Pre-processing
This module applies to both visualizer (1) and analyzer (2). It determines how the sample is processed before any analysis takes place.

* **Compression**: This step is used to reduce the size of the data file to speed up the analysis and also to increase the deconvolution process, which otherwise tends to overestimate the number of peaks in relatively large peaks. It is done by binning scans into a smaller number of scans. The binning factor is determined by the user, who sets a target number of scans. The software then calculates the binning factor required to achieve this target number of scans.
  * *CRITICAL*: the binning is conducted per ion (m/z) channel, not the TIC. This maintains the integrity of peaks, while reducing the file size.
* **Cutoff times**: Optional. Use this to cut out parts of the chromatogram that are not relevant to the analysis. For example, if you are only interested in the volatile compounds, you can cut out the part of the chromatogram that contains the non-volatile compounds. Use this to allow easier focus on areas of interest and also to speed up all analyses.
* **Electric noise reduction**: Smoothes the curve by removing high frequency noise. It applies a polynomial smoothing algorithm (Savitzky-Golay). The user can set the window size. The larger the window size, the more smoothing is applied, but some peaks may lose their shape. Apply carefully and keep the default if not sure. From early tests, this can sometimes be quite aggressive, but can also "rescue" samples dominated by very large and irregular peaks by smoothing them and reducing their intensity. Use with care.
* **Remove common contaminants**: This step removes ions that are commonly found in GCMS analysis, but are not relevant to the analysis. These include 18 (water), 28 (nitrogen), 32 (oxygen), 40 (argon), 44 (carbon dioxide). Ion channels are completely removed from the dataset. This means that you won't see them in the chromatogram and they will not be used for annotation.
* **Column bleed**: This step corrects for the increased column bleed in temperature ramps. It is done by calculating a local minimum, assuming that this is the baseline. The baseline is then subtracted from the chromatogram within a certain window. The window size is determined by the user and should be approximately the width of the peaks you are interested in in scans. Note that this as well acts to tame very large and irregular peaks. It will make them more symmetrical, smaller, and more quantifiable, but in most cases at the cost of underestimating their real intensity.
* **Spectral cleaning**: This step removes very minor ions from each scan. It is done by calculating the relative intensity of the ion in the scan and comparing each to a threshold determined by the user (in %). For example, if the threshold is set to 1, ions representing less than 1% of the total intensity in the scan are removed.

### 2. Deconvolution
This module extracts pure compound spectra from complex co-eluting peaks. It uses multivariate curve resolution (MCR-ALS) to identify the number of components and isolate their individual profiles.

* **Variance Threshold**: Sets the relative variance threshold for Singular Value Decomposition (SVD). It dictates what proportion of variance a component must explain to be considered a 'true' chemical signal rather than noise. Lowering this value will lead to the detection of more of the smaller peaks, at the cost of incorrectly identifying noise as genuine peaks.
* **Noise Offset**: Adds a small constant offset when calculating variable purity during the SIMPLISMA initial guess step. Increasing this reduces the chance of selecting pure noise as a starting point for deconvolution, keeping the focus on actual peaks, but setting it too high might cause you to miss very small real peaks in a noisy background.
* **Minimum Area**: The absolute minimum area threshold a deconvoluted peak's profile must meet to be retained in the final list. Raising this value will aggressively filter out small, insignificant peaks from the final list, giving a cleaner summary of only your major constituents.
* **Baseline Threshold**: The absolute baseline intensity threshold used in topological segmentation and the SVD absolute variance check. It is initially calculated automatically based on the sample noise level. Raising this prevents the algorithm from attempting to split regions of pure baseline noise into features, thereby reducing false positives but capturing fewer genuine peaks.
* **Window Expansion**: Determines how much the Region of Interest (ROI) boundaries are padded (in scans) around detected peak regions before running MCR-ALS. Increasing this value helps capture the full tailing of a peak, providing better spectral reconstruction, but could inadvertently merge adjacent peaks if set too large.

### 3. Identification
This module matches the deconvoluted pure spectra against reference mass spectral libraries to assign compound identities.
The library included is the MONA library, which is a comprehensive library of mass spectra of natural products: MassBank of North America (MoNA; https://mona.fiehnlab.ucdavis.edu/, RRID:SCR_015536).
The user can view the library and append new entries via the menu. The system accepts MSP files and parses them automatically.

The identification is based on the cosine similarity between the experimental spectrum and the library spectrum, and the retention index.
Since RI is often missing for some compounds, the list of possible IDs includes compounds not having RI values. The hit table will show the RI values for the compounds that have them, and will show "N/A" for the compounds that do not have RI values.

#### Adjustable Features:
* **ID Column**: Selects the stationary phase column type (e.g., DB5-like). This ensures that retention indices generated from the sample can be correctly compared against the specific reference library values for that chemistry.
* **RI Penalty**: Determines the strictness of the retention index tolerance window ("None", "Light", "Standard", "Heavy"). Changing this to "Heavy" strictly enforces RI matching within a very tight window, reducing false compound identifications. However, it might reject correct matches if your chromatogram's RI calibration is slightly off.
* **Forward Score**: Determines how similar the candidate's full experimental spectrum must be to the library spectrum based on a cosine similarity score (0-999). Example: Increasing this to 900 guarantees high overall spectral similarity but may miss compounds whose spectra are slightly distorted by co-eluting contaminants.
* **Reverse Score**: Determines spectral similarity based ONLY on the m/z peaks that are present in the library entry, ignoring any extra peaks found in your sample. Example: Setting this lower than the forward score allows the system to confidently match compounds even when the experimental peak is unavoidably contaminated by neighboring impurities.
* **Library Choice**: Determines which spectral library database the matcher is searching against (e.g., "Global library").
* **Exclude by kingdom**: FUTURE feature. Will instruct the system to exclude potential IDs if they have never been seen in the kingdom before.

#### Unchangeable Algorithmic features:
* **Sparse Matrix Cosine Similarity**: The underlying matching process applies a rapid, sparse matrix-based cosine similarity calculation. It effectively computes the dot product of the query component against all library entries concurrently in integer mass bins. This enables near-instantaneous library screening.
* **Dynamic RI Tolerance Window**: The RI Penalty applies a dynamic tolerance window across the run time. Because temperature programming in GC often causes earlier-eluting peaks to vary more in retention index than later ones, the algorithm automatically provides up to +20% more RI tolerance early in the run, tapering linearly to its standard rigid tolerance at an RI of 800.
* **Reverse Score Masking**: When calculating the reverse score, the algorithm physically masks out any m/z values in your experimental spectrum that don't exist in the reference spectrum. This makes the reverse matching process fundamentally robust against un-deconvoluted overlapping peaks and background anomalies.

### 4. Batch analysis
This allows to apply the pipeline to multiple samples at once. Simply upload an alkane standard file, select the files, and run the analysis.
