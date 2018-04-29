## ModelData
Contains data used by Learner and Predictor objects. Provides functions for tokenizing and scaling data as well as converting data to format suitable for Keras model input.

### Constructor
(input_data, settings_filename='')

Pass a pandas dataframe object. Optionally, pass the filename of a previously saved settings file. Do not include the .pkl extention.

### Properties
* **label_column** - Name of column in input data that holds the label value
* **key_column** - (Optional) Name of column that uniquely represents each row in input data. This value is included in prep_data even if it is not a feature or a label. Useful as a reference back to source data.
* **category_columns** - List of column names holding any values not intended to be used as a number e.g. words or id numbers. Values will be tokenized into integer id values.
* **numeric_columns** - List of column names holding numeric measure values e.g. dollar amounts, counts. Note that extreme outlier values can detract from model performance. Values will be scaled. Missing values will be imputed with the mean value for each column. The label column will not be scaled. 
* **sequence_columns** - List of column names that contain a list of category or numeric values. All sequence columns should contain the same number of values in each row. That is, each position in each sequence column should correspond to one another. The label column cannot be a sequence.
* **validation_split** - The percentage of input rows to set aside for training validation
* **max_validation** - The maximum number of rows to use for validation. Overrides validation_split value.
* input_data
* prep_data
* value_index
* index_value
* imputers
* scalers
* training_features
* training_labels
* validation_features
* validation_labels

