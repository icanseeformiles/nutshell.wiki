## ModelData
Contains data used by Learner and Predictor objects. Provides functions for tokenizing and scaling data as well as converting data to format suitable for Keras model input.

### Constructor
(input_data, settings_filename='')

Pass a pandas dataframe object. Optionally, pass the filename of a previously saved settings file. Do not include the .pkl extention.

### Properties
* *input_data
* *prep_data
* *training_features
* *training_labels
* *validation_features
* *validation_labels
* *label_column
* *key_column
* *category_columns
* *numeric_columns
* *sequence_columns
* *value_index
* *index_value
* *validation_split
* *max_validation
* *imputers
* *scalers
