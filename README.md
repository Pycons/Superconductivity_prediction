The folder 'data' contains the dataset downloaded from the GitHub repository of the reference paper (NeurIPS_ML4PS_2024_79.pdf). The data are split into two files:
- 'success.csv': superconducting compounds;
- 'fail.csv': non-superconducting compounds, which have a critical temperature of zero.
Both files have the same four columns:
1. *(unnamed)*: row index within the file, starting from 0;
2. 'Unnamed: 0': index of the compound in the original, complete dataset before it was split into the two files;
3. 'Compound': chemical formula of the material;
4. 'Tc': measured critical temperature, in Kelvin.

The file 'make_dataset.py' is used to create the training set and test set from the csv files in 'data' the duplicate and unreadable data arre eliminated and the remaining samples are randomly divided in a training set and a validation set.

The file 'plot dataset.py' is used to create some plots that are usefull to visualize the dataset and understand the characteristics of the material it contains. Precisely it plots the distribution of the critical temperatures, the element distribution and the most frequent elements. These plots are saved in the folder 'data_plots' in the folder 'plots'. 

The file 'make_model.py' is the core of the project, it defines the class TwoHeadNet, that inherits from the pytorch neural network class. In this files the methods and attributes of the class TwoHeadNet, these tools allow to train the network, calculate its outputs and evaluate its performance on the dataset.

The files 'small_16_creation.py', 'intermediate_creation.py', 'Kaplan_creation.py', 'big_kaplan_creation.py', create different networks and train them on the training set. The files'small_16_evalution.py', 'intermediate_evaluation.py', 'Kaplan_evaluation.py', 'big_kaplan_evaluation.py' evaluate their performance.

The file 'error_analysis.py' creates many plots, such as the confusion matrix of the classification branch or the critical temperature distribution of the samples with the highest classification/regression error. The goal of these plots is to understand what the model has actually learned from the dataset and what are its weaknesses and strenghts.
