from astronomaly.data_management import image_reader
from astronomaly.preprocessing import image_preprocessing
from astronomaly.dimensionality_reduction import pca
from astronomaly.anomaly_detection import protege
from astronomaly.visualisation import umap_plot
from astronomaly.utils import utils
import os
import pandas as pd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# To run this script (from this directory) and launch Astronomaly type:
# python <path_to_astronomaly>/astronomaly/frontend/run_server.py mgcls_protege.py
# Note you need to set the location of the data and your features which are
# extracted at the same coordinates as in the catalogue file

def hex_to_rgb(hex_string):
    return tuple(int(hex_string[i: i + 2], 16) / 255 for i in (0, 2, 4))
    
dry_ice_cmap = LinearSegmentedColormap.from_list(
    'dry_ice', [hex_to_rgb('04000a'), 
                hex_to_rgb('8200ff'), 
                hex_to_rgb('00d7ff'),
                hex_to_rgb('ffffff')])

# Replace with your data directory
data_dir = '/home/michelle/BigData/Anomaly/Meerkat_data/MGCLS_enhanced/'
image_dir = os.path.join(data_dir, 'Farcsec_collapsed', '')
# Assumes you're running from the scripts directory
output_dir = ("../astronomaly_output/")
cat_dir = "../catalogue/" 
features_file = "../features/mgcls_byol_features.parquet"

list_of_files = os.listdir(image_dir)
list_of_files = [f for f in list_of_files if f[-5:] == '.FITS']

catalogue = pd.read_csv(cat_dir + "protege_catalogue.csv")
catalogue.rename(columns={'obj_size_pixels': 'obj_size'}, inplace=True)


window_size = 128

# This preprocessing would be used by the feature extractor but isn't used
# here because I've already got extracted features
image_transform_function = [
    image_preprocessing.image_transform_sigma_clipping,
    image_preprocessing.image_transform_remove_negatives,
    image_preprocessing.image_transform_scale]

# This transforms the images for display to the human
display_transform_function = [
    image_preprocessing.image_transform_inverse_sinh,
    image_preprocessing.image_transform_scale]

# plot_cmap = 'hot'
plot_cmap = dry_ice_cmap
dim_reduction = 'pca'
force_rerun = False

if not os.path.exists(output_dir):
    os.makedirs(output_dir)


def run_pipeline():
    """
    Run the full astronomaly pipeline run on image data

    Returns
    -------
    pipeline_dict : dictionary
        Dictionary containing all relevant data including cutouts, features 
        and anomaly scores

    """
    # print(catalogue)
    image_dataset = image_reader.ImageDataset(
        directory=image_dir,
        list_of_files=list_of_files,
        window_size=window_size, 
        output_dir=output_dir, 
        plot_square=False,
        transform_function=image_transform_function,
        display_transform_function=display_transform_function,
        plot_cmap=plot_cmap,
        catalogue=catalogue,
        adaptive_sizing=True,
        min_window_size=0,
        display_image_size=256,
        display_interpolation='bicubic'
        ) # noqa


    # This is just a dataframe where the index should correspond to objid
    # in the catalogue and the rest of the columns are your features
    # Because these are expensive to run, I usually run them elsewhere
    features_original = pd.read_parquet(features_file)
       
    
    print('features', len(image_dataset.index), features_original.shape)

    # In case you're running a subset of data
    features = features_original.loc[image_dataset.index]

    if dim_reduction == 'pca':
        pipeline_pca = pca.PCA_Decomposer(force_rerun=force_rerun, 
                                          output_dir=output_dir,
                                          threshold=0.95)
        features = pipeline_pca.run(features)
        print('Number of components:', features.shape[1])

    # Initial sort using PCA - helps Protege start with a good sample
    initial_steps = 10
    sorted_features = features.sort_values(features.columns[0])
    selected_inds = np.linspace(
        0, len(sorted_features)-1, initial_steps, dtype='int')
    selected_inds = sorted_features.index[selected_inds]
    anomaly_scores_df = pd.DataFrame(
        [0]*len(sorted_features), 
        index=sorted_features.index,
        columns=['score'])
    anomaly_scores_df.loc[selected_inds] = 5

    anomaly_scores_df = anomaly_scores_df.sort_values('score', ascending=False)
    anomaly_scores_df['human_label'] = [-1]*len(anomaly_scores_df)
    # Once Protege is trained, the active learning scores will be in 
    # "trained_score". The "score" column is only used for sorting (due to
    # compatibility with the NeighbourScore approach)


    try:
        # If you've already scored some sources, they'll be found here
        # Delete this file or press the "delete labels" button to start over
        labels_file = "ml_scores.csv"
        df = pd.read_csv(
            os.path.join(output_dir, labels_file), 
            index_col=0,
            dtype={'human_label': 'int'})
        print('ml_scores file found')
        df.index = df.index.astype('str')

        inds = df.index[np.in1d(df.index, anomaly_scores_df.index)]
        anomaly_scores_df.loc[inds, 'human_label'] = df.loc[inds,'human_label']
        print(f"{(anomaly_scores_df.human_label!=-1).sum()} labels added")

    except FileNotFoundError:
        pass

    pipeline_active_learning = protege.GaussianProcess(
        features, output_dir=output_dir, force_rerun=force_rerun,
        ei_tradeoff=3
    )

    # How many objects to include on the visualisation plot
    # unfortunately this is limited by the JavaScript library I use
    N_vis = 2000
    rng = np.random.RandomState(42) # To get the same points each run
    rand_inds = rng.choice(features.index, size=N_vis, replace=False)
    if features.shape[1] == 2:
        vis_plot = features.loc[rand_inds]
    else:
        pipeline_umap = umap_plot.UMAP_Plot(
            force_rerun=force_rerun,
            output_dir=output_dir,
            max_samples=2000, shuffle=True,
            n_neighbors=10, min_dist=0.0)
        vis_plot = pipeline_umap.run(features.loc[rand_inds])

    return {'dataset': image_dataset, 
            'features': features, 
            'anomaly_scores': anomaly_scores_df,
            'visualisation': vis_plot, 
            'active_learning': pipeline_active_learning}
