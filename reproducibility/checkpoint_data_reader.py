import pickle
from pathlib import Path
SAFE={
 ('pandas','DataFrame'),
 ('pandas','Index'),('pandas','RangeIndex'),
 ('pandas.arrays','ArrowStringArray'),('pandas','StringDtype'),
 ('pandas.core.frame','DataFrame'),('pandas.core.internals.managers','BlockManager'),
 ('pandas._libs.internals','_unpickle_block'),('pandas.core.arrays.string_arrow','ArrowStringArray'),
 ('pandas.core.arrays.string_','StringDtype'),('pandas.core.indexes.base','_new_Index'),
 ('pandas.core.indexes.base','Index'),('pandas.core.indexes.range','RangeIndex'),
 ('numpy._core.numeric','_frombuffer'),('numpy.core.numeric','_frombuffer'),('numpy','dtype'),
 ('numpy','ndarray'),('numpy._core.multiarray','scalar'),('numpy.core.multiarray','scalar'),
 ('pyarrow.lib','_restore_array'),('pyarrow.lib','type_for_alias'),('pyarrow.lib','py_buffer'),
 ('builtins','slice'),
}
class DataCheckpointReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name) not in SAFE:raise ValueError(f'Unsupported checkpoint type: {module}.{name}')
        if name=='StringDtype':
            import pandas as pd
            # pandas 3 adds an NA-metadata argument; only the dataframe's
            # string dtype metadata needs adapting to the installed reader.
            return lambda storage='python',*metadata:pd.StringDtype(storage=storage)
        if module.startswith('numpy._core.'):
            module=module.replace('numpy._core.','numpy.core.',1)
        return super().find_class(module,name)
def load_checkpoint(path):
    with Path(path).open('rb') as f:return DataCheckpointReader(f).load()
