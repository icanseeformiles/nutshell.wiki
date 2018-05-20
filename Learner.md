## Learner
Provides properties and methods for constructing and training a new Keras model. The standard model will train sequential columns using pairs of LSTM and Dropout layers - and non-sequential layers with pairs of Dense/Dropout layers. The number (depth) of layer pairs is configurable. If both sequential and non-sequential columns are provided, then two separate paths with the above pairs will be generated with their results merged followed by a final Dense layer before the final model output.

The output can be binary, numeric, or categorical. Also, the final Dense layer can be used to expose a vector representation of the input.

### Constructor
([[modeldata|ModelData]])

Pass an existing [[ModelData|ModelData]] object populated with data prepared and split.

### Properties
* **modeldata** - reference to [[ModelData|ModelData]] object passed at instantiation
* **hidden_layers** number of hidden dense/lstm-dropout layer pairs to include in model. default = 2
* **label_type** - currently only binary is supported
* **model** - a Keras Model object - set during the build_model() method or set by user.
* **category_inputs** -  list if categorical input columns not including label column
* **category_factors** - Dictionary - the number of embedding factors to include in the model for each category_input column. Default values are set when modeldata is passed at instantiation. These values can be modified manually e.g. learner.category_factors['state'] = 5 to create an embedding layer with 5 factors for the _state_ input.
numeric_inputs = []
output_factors = 50 # number of factors in the representational output vector
        self.batch_size = 32 # number of rows to process in a batch during training or inference. high number = faster + more gpu memory usage
        self.lstm_units = 24 # number of LSTM memory cells
        self.dropout_rate = .20 # default dropout percentage for hidden layers
        self.gpu = False # whether or not gpu batching is being used - for LSTM implementation setting
