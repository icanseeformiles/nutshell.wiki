## Learner
Provides properties and methods for constructing and training a new Keras model. The standard model will train sequential columns using pairs of LSTM and Dropout layers - and non-sequential layers with pairs of Dense/Dropout layers. The number (depth) of layer pairs is configurable. If both sequential and non-sequential columns are provided, then two separate paths with the above pairs will be generated with their results merged followed by a final Dense layer before the final model output.

The output can be binary, numeric, or categorical. Also, the final Dense layer can be used to expose a vector representation of the input.

## Example
```
import pandas as pd
from nutshell import ModelData, Learner

data = ModelData(pd.read_csv('titanic_train.csv'))
data.category_columns = ['Survived', 'Pclass', 'Sex', 'Embarked']
data.numeric_columns = ['Age', 'SibSp', 'Parch', 'Fare']
data.label_column = 'Survived'
data.prepare_data()
data.split_data(shuffle=True)

learner = Learner(data)
learner.build_model()
learner.train_model(filename='titanic', epochs=10)
```

### Constructor
([[modeldata|ModelData]])

Pass an existing [[ModelData|ModelData]] object populated with data prepared and split.

### Properties
* **modeldata** - Reference to [[ModelData|ModelData]] object passed at instantiation
* **hidden_layers** - Number of hidden dense/lstm-dropout layer pairs to include in model. default = 2
* **label_type** - Currently only binary is supported
* **model** - a Keras Model object - set during the build_model() method or set by user.
* **category_inputs** -  List of categorical input columns not including label column
* **category_factors** - Dictionary - the number of embedding factors to include in the model for each category_input column. Default values are set when modeldata is passed at instantiation. These values can be modified manually e.g. learner.category_factors['state'] = 5 to create an embedding layer with 5 factors for the _state_ input.
* **numeric_inputs** - List of numeric input columns not including label column
* **output_factors** -  Number of factors in final dense layer before output
* **batch_size** - Number of rows to process in a batching during training. Higher number is fast with a GPU but is limited by GPU memory. Default = 32
* **lstm_units** - When sequential columns are included in data, LSTM layers are included in model. LSTMs have a configured number of memory cells. A higher value may add accuracy to the model but requires more time and resources to train. Default = 24
* **dropout_rate** - Dropout layers are included in all models. This value represents the percent of the layer to drop/forget during training - which can help prevent overfitting. A higher value may provide a higher validation accuracy, but will extend training time. Default = .20
* **gpu** - Whether or not a GPU will be available during training. Used to set implementation setting on LSTMs. Default = False
