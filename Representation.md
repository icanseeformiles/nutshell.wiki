## Representation
Provides functions to manipulate embedding vectors - such as dimensionality reduction for visualization and clustering for segmentation.

## Example
```
from nutshell import Representation

embarked_embeddings = learner.extract_embedding('Embarked')
embarked_representation = Representation(embarked_embeddings)
embarked_representation.calculate_clusters(5)
```

### Constructor
(embeddings)

Pass a list of lists - usually generated using the Learner.extract_embeddings() method. The first list in the outer list contains a list of vectors. The second list, if present, contains a list of category values which is useful for identifying what specifically the vectors are describing.

### Properties
* **model** - Keras model object loaded during instantiation

### Methods
* **calculate_clusters**(cluster_count) - Performs K-Means clustering on all vectors and places the cluster index in the clusters property
* **reduce_dimensions**(dimension_count) - Performs a TSNE dimensionality reduction down to the number passed by dimension_count. This can be useful, for example, to convert 50 dimensional vectors to 2 dimensions so that they can be visualized in a graph.
* **plot_2d**(max_points=1000) - Plot a 2 dimensional graph of the vector values in python interface