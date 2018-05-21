# nutshell
A tiny python library for building quick deep learning prototypes with Keras

[[Object Model|Object Model]]

## Summary

A small python library to help reduce the coding and debugging time required to build and train a Keras deep learning model.

The library is intended to be used on structured input data (rows and columns) and best used for binary or multi-class classification problems and simple NLP.

To use the library you'll need: Anaconda, Python 3, and Keras packages installed. Tensorflow is optional but this library is only tested with it installed.

To use the library you do not need extensive knowledge of deep learning, but it always helps to understand the fundamentals to get the best results.

A nutshell model may not always create the most optimal model possible, but will allow for fast prototyping and idea testing with only a few lines of code.

The library performs many of the data preparation and model construction tasks required during the life cycle of a deep learning project. This includes:

- Tokenization of categorical data values
- Scaling of numeric data values
- Generation of false/negative samples to build autoencoders
- Conversion of pandas dataframes into format suitable for Keras model input
- Splitting of data into training and validation sets
- Automatic construction of Keras model based on a small set of configuration values
- Handy training features including automatic learning rate adjustment, automatic model saving
- Saves all tokenizers and numeric scalers to a single file
- Output of hidden layer / embedding vectors useful for transfer learning and autoencoders
- Representation class useful for manipulating vector values for clustering, dimension reduction and visualization

## One-Size-Fits-All Model

The nutshell model can accommodate most structured data.

- Accepts Pandas dataframe objects as inputs
- Accepts categorical or numeric data
  - Categorical values do not have to be pre-tokenized. The LearningData class will map all unique values to tokens.
  - Numeric values do not have to be pre-normalized
- Accepts single values or sequences of values
  - For example, a column value can be 'California' or the list ['California', 'Arizona', 'Utah']
  - If multiple sequence values are provided:
    - Each position in each list should correspond to each other. e.g. position 1 in all lists = day 1, position 2 = day 2, etc.
    - All sequences will all be padded/truncated to the same length for training
- Processes all sequential values through an LSTM recurrent neural network stack with dropout layers to reduce overfitting
- Processes all individual values through a dense layer stack with dropout layers to reduce overfitting
- Results of sequential and individual processing are merged to produce the final result
  - Separate processing for individual and sequential values reduces the need for many duplicate values in sequences
- The resulting Keras model is exposed as a property and is available to modify and perform all available Keras functionality once the base model is built
  


