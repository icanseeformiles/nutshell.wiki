## Predictor
Uses a trained Keras model to make predictions on test data.

## Example
```
import pandas as pd
from nutshell import ModelData, Predictor

test_data = ModelData(pd.read_csv('titanic_test.csv'), settings_filename = 'titanic_settings')
test_data.prepare_data()
predictor = Predictor('titanic_model', test_data)
```

### Constructor
(model_filename, [[modeldata|ModelData]])

Pass the filename of the saved Keras model. Do not include .h5 extension. Also pass an existing [[ModelData|ModelData]] object populated with data prepared. The modeldata settings should correspond with the settings used during training. Those settings are saved automatically during model training.

### Properties
* **model** - Keras model object loaded during instantiation
* **modeldata** - [[ModelData|ModelData]] object passed during instantiation
* **score_column** - Column that the prediction will be placed in during score() method. Default = 'score'
* **features** - Input features converted to Keras input format. Set automatically at instantiation.
* **gpu** - See Learner.GPU -  Default = False
* **batch_size** - See Learner.batch_size - Default = 32

### Methods
* **score**() - Makes predictions based on input data and places score values in score_column. Category type labels will create a score for each category value.
* **encode**(include_keys=True) - Instead of making predictions that return a single score, return a list of representation vectors in a format suitable to pass to [[Representation|Representation]] class constructor. 
* **encoder_model**() - Returns a Keras model with the output layer removed, leaving the output of the final Dense layer of the model. This can be used to create an encoding of the input data. The number of factors in this layer is set with Learner.output_factors