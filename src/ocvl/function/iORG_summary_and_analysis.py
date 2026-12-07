#  Copyright (c) 2025. Robert F Cooper
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
import gc
import json
import os
import multiprocessing as mp
import shutil
import sys
import warnings
from pathlib import Path, PurePath
from tkinter import filedialog,  messagebox
import logging
import colorama
import cv2
import numpy as np
from packaging.version import Version, parse
import pandas as pd
from colorama import Style, Fore
from file_tag_parser.tags.file_tag_parser import FileTagParser
from file_tag_parser.tags.json_format_constants import DataFormat, AcquisiPaths

import matplotlib as mpl

mpl.use('QtAgg')
os.environ["QT_API"] = "pyside6"

from matplotlib import pyplot as plt

from datetime import datetime
from matplotlib.lines import Line2D
from scipy.stats import t, pearsonr

import ocvl.function
from ocvl.function.analysis.iORG_signal_extraction import extract_n_refine_iorg_signals
from ocvl.function.analysis.iORG_profile_analyses import summarize_iORG_signals, iORG_signal_metrics, \
    iORG_signal_correlation, _determine_pre_n_post_stim_frms
from ocvl.function.display.iORG_data_display import display_iORG_pop_summary, display_iORG_pop_summary_seq, \
    display_iORG_summary_histogram, display_iORG_summary_overlay, display_iORGs, display_segmentation
from ocvl.function.utility.dataset import initialize_and_load_dataset, Stages, \
    obtain_analysis_output_path
from ocvl.function.utility.json_format_constants import PreAnalysisPipeline, MetaTags, DataTags, \
    AcquisiParams, \
    SummaryParams, ControlParams, DisplayParams, \
    MetricTags, Analysis, SegmentParams, ConfigFields, DebugParams, MetricParams
from ocvl.function.utility.log_formatter import LogFormatter
from ocvl.function.utility.resources import  save_video

def iORG_summary_and_analysis(analysis_path = None, config_path = Path()):
    """
    The main entry point for running iORG extraction, summary and analysis. This function performs all of the analysis
    stages described in the F(Cell) wiki, only taking in the root path for analysis, as well as the path of the
    configuration file.

    :param analysis_path: The folder path that will be evaluated for iORG analysis. Depending on the configuration, it
                          may also recurse into child folders to search for more data to analyze.
    :param config_path: The file path to the .json configuration.
    :return: The database of all data analyzed.
    """

    mpl.rcParams['lines.linewidth'] = 2.5
    mpl.rcParams['axes.spines.right'] = False
    mpl.rcParams['axes.spines.top'] = False

    dt = datetime.now()
    start_timestamp = dt.strftime("%Y%m%d_%H%M%S")

    logger = logging.getLogger("ORG_Logger")


    # Grab all the folders/data here.
    filename_parser = FileTagParser.from_json(config_path, Analysis.NAME)
    dat_form = filename_parser.json_dict

    conf_vers = parse(dat_form.get(ConfigFields.VERSION, "0.0.0.0") ).release
    soft_vers = parse(ocvl.function.__version__).release

    if conf_vers[1] < soft_vers[1]:
        logger.warning("Major version of selected configuration file is older than F-Cell. Analysis may not perform correctly.")

    allData = filename_parser.parse_path(analysis_path, dat_form.get(Analysis.NAME).get(AcquisiParams.RECURSIVE_SEARCH))

    # If our control data comes from the file structure, then prep to check for it in case its in the config.
    control_params = dat_form.get(Analysis.NAME).get(ControlParams.NAME, None)
    if control_params is not None:
        control_loc = control_params.get(ControlParams.LOCATION, "folder")
        if control_loc == "folder":
            control_folder = control_params.get(ControlParams.FOLDER_NAME, "control")
            controlData = filename_parser.parse_path(Path(analysis_path).joinpath(control_folder))
            allData = pd.concat([allData, controlData], ignore_index=True)
            allData = allData.drop_duplicates(subset=[AcquisiPaths.DATA_PATH])

    # If loading the file fails, tell the user, and return what data we could parse.
    if allData.empty or allData.loc[allData[DataFormat.FORMAT_TYPE] == DataFormat.VIDEO].empty:
        logger.error("Unable to detect viable datasets with the data formats provided. Please review your dataset format.")
        return allData

    analysis_dat_format = dat_form.get(Analysis.NAME)
    preanalysis_dat_format = dat_form.get(PreAnalysisPipeline.NAME, dict())
    pipeline_params = preanalysis_dat_format.get(PreAnalysisPipeline.PARAMS, dict())
    analysis_params = analysis_dat_format.get(Analysis.PARAMS, dict())
    display_params = analysis_dat_format.get(DisplayParams.NAME, dict())
    modes_of_interest = analysis_params.get(Analysis.MODALITIES)

    # If we don't have any modalities that we're interested amongst our videos
    if modes_of_interest is not None:
        if not allData.loc[allData[DataFormat.FORMAT_TYPE] == DataFormat.VIDEO][DataTags.MODALITY].isin(modes_of_interest).any():
            logger.error("None of the datasets detected match the modalities selected. Please review your dataset format.")
            return allData
    elif DataTags.MODALITY in allData.columns:
        modes_of_interest = allData.loc[allData[DataFormat.FORMAT_TYPE] == DataFormat.VIDEO][DataTags.MODALITY].unique().tolist()
    else:
        modes_of_interest = [""]
        allData.loc[:,DataTags.MODALITY] = ""


    seg_params = analysis_params.get(SegmentParams.NAME, dict())
    seg_pixelwise = seg_params.get(SegmentParams.PIXELWISE, False)  # Default to NO pixelwise analyses. Otherwise, add one.

    # Snag all of our parameter dictionaries that we'll use here.
    # Default to an empty dictionary so that we can query against it with fewer if statements.
    control_params = analysis_dat_format.get(ControlParams.NAME, dict())
    control_loc = control_params.get(ControlParams.LOCATION, "implicit")
    control_folder_name = control_params.get(ControlParams.FOLDER_NAME, "control")

    sum_params = analysis_params.get(SummaryParams.NAME, dict())

    # Population summary configuration
    pop_sum_params = sum_params.get(SummaryParams.POPULATION, dict())
    pop_sum_control = pop_sum_params.get(SummaryParams.CONTROL, "none")
    pop_sum_method = pop_sum_params.get(SummaryParams.METHOD, "rms")
    pop_sum_window = pop_sum_params.get(SummaryParams.WINDOW_SIZE, 1)
    pop_metric_params = pop_sum_params.get(SummaryParams.METRICS, dict())
    pop_metrics_measured_to = pop_metric_params.get(SummaryParams.MEASURED_TO, "stim-relative")
    pop_metrics_units = pop_metric_params.get(SummaryParams.UNITS, "time")
    pop_metrics_type = pop_metric_params.get(SummaryParams.TYPE, ["amp", "amp_imp_time"])

    # Individual summary configuration
    indiv_sum_params = sum_params.get(SummaryParams.INDIVIDUAL, dict())
    indiv_sum_control = indiv_sum_params.get(SummaryParams.CONTROL, pop_sum_control)
    indiv_sum_method = indiv_sum_params.get(SummaryParams.METHOD, pop_sum_method)
    indiv_sum_window = indiv_sum_params.get(SummaryParams.WINDOW_SIZE, pop_sum_window)
    indiv_drop_extrema = indiv_sum_params.get(SummaryParams.DROP_EXTREMA, None)
    indiv_metric_params = indiv_sum_params.get(SummaryParams.METRICS, dict())
    indiv_metrics_measured_to = indiv_metric_params.get(SummaryParams.MEASURED_TO, pop_metrics_measured_to)
    indiv_metrics_units = indiv_metric_params.get(SummaryParams.UNITS, pop_metrics_units)
    indiv_metrics_type = indiv_metric_params.get(SummaryParams.TYPE, pop_metrics_type)

    pop_metric_tag_map = {}
    for metric in pop_metrics_type:
        # Need to do this in a pythonic way. Honestly it's fucking hideous.
        match metric:
            case MetricParams.AUR:
                pop_metric_tag_map[metric] = MetricTags.AUR
            case MetricParams.AURD:
                pop_metric_tag_map[metric] = MetricTags.AURD
            case MetricParams.AMPLITUDE:
                pop_metric_tag_map[metric] = MetricTags.AMPLITUDE
            case MetricParams.LOG_AMPLITUDE:
                pop_metric_tag_map[metric] = MetricTags.LOG_AMPLITUDE
            case MetricParams.AMP_IMPLICIT_TIME:
                pop_metric_tag_map[metric] = MetricTags.AMP_IMPLICIT_TIME
            case MetricParams.HALFAMP_IMPLICIT_TIME:
                pop_metric_tag_map[metric] = MetricTags.HALFAMP_IMPLICIT_TIME
            case MetricParams.RECOVERY_PERCENT:
                pop_metric_tag_map[metric] = MetricTags.RECOVERY_PERCENT

    indiv_metric_tag_map = {}
    for metric in indiv_metrics_type:
        # Need to do this in a pythonic way. Honestly it's fucking hideous.
        match metric:
            case MetricParams.AUR:
                indiv_metric_tag_map[metric] = MetricTags.AUR
            case MetricParams.AURD:
                indiv_metric_tag_map[metric] = MetricTags.AURD
            case MetricParams.AMPLITUDE:
                indiv_metric_tag_map[metric] = MetricTags.AMPLITUDE
            case MetricParams.LOG_AMPLITUDE:
                indiv_metric_tag_map[metric] = MetricTags.LOG_AMPLITUDE
            case MetricParams.AMP_IMPLICIT_TIME:
                indiv_metric_tag_map[metric] = MetricTags.AMP_IMPLICIT_TIME
            case MetricParams.HALFAMP_IMPLICIT_TIME:
                indiv_metric_tag_map[metric] = MetricTags.HALFAMP_IMPLICIT_TIME
            case MetricParams.RECOVERY_PERCENT:
                indiv_metric_tag_map[metric] = MetricTags.RECOVERY_PERCENT

    pop_overlap_params = display_params.get(DisplayParams.POP_SUMMARY_OVERLAP, dict())
    debug_params = analysis_dat_format.get(DebugParams.NAME, dict())
    pop_seq_params = display_params.get(DisplayParams.POP_SUMMARY_SEQ, dict())
    indiv_overlap_params = display_params.get(DisplayParams.INDIV_SUMMARY_OVERLAP, dict())
    indiv_summary = display_params.get(DisplayParams.INDIV_SUMMARY, dict())
    saveas_ext = display_params.get(DisplayParams.SAVEAS, ["png"])

    # Debug parameters. All of these default to off, unless explicitly flagged on in the json.


    metadata_params = None
    if analysis_dat_format.get(MetaTags.METATAG) is not None:
        metadata_params = analysis_dat_format.get(MetaTags.METATAG)
        metadata_form = metadata_params.get(DataFormat.METADATA)

    # If we've selected modalities of interest, only process those; otherwise, process them all.
    if modes_of_interest is None:
        modes_of_interest = allData[DataTags.MODALITY].unique().tolist()
        logger.warning("NO MODALITIES SELECTED! Processing all....")

    grouping = pipeline_params.get(PreAnalysisPipeline.GROUP_BY)
    if grouping is not None:
        for row in allData.itertuples():
            #print(grouping.format_map(row._asdict()))
            allData.loc[row.Index, PreAnalysisPipeline.GROUP_BY] = grouping.format_map(row._asdict())

        groups = allData[PreAnalysisPipeline.GROUP_BY].unique().tolist()
    else:
        allData[PreAnalysisPipeline.GROUP_BY] = ""
        groups = [""]  # If we don't have any groups, then just make the list an empty string.

    output_folder = analysis_params.get(Analysis.OUTPUT_FOLDER)
    if output_folder is None:
        output_folder = PurePath("Results")
    else:
        output_folder = PurePath(output_folder)


    subfolder_flag = 0

    if analysis_params.get(Analysis.OUTPUT_SUBFOLDER, True): #Is output subfolder field true (ie does the user want to save to a subfolder?)
        output_subfolder_method = analysis_params.get(Analysis.OUTPUT_SUBFOLDER_METHOD) #Check subfolder naming method
        if output_subfolder_method == 'DateTime': #Only supports saving things to a subfolder with a unique timestamp currently
            output_dt_subfolder = PurePath(start_timestamp)
        else:
            output_dt_subfolder = PurePath(start_timestamp)


    with (mp.Pool(processes=mp.cpu_count() // 3) as the_pool):
        # First break things down by group, defined by the user in the config file.
        # We like to use (LocX,LocY), but this is by no means the only way.
        group_display_dict = {}  # A dictionary to store our figure labels and associated filenames for easy saving later- used for cross group figures.
        for group in groups:

            group_filter = allData[PreAnalysisPipeline.GROUP_BY] == group

            # Extract all of the unique values that we'll be iterating over for the analyses.
            if DataTags.DATA_ID in allData:
                subject_IDs = allData.loc[group_filter, DataTags.DATA_ID].unique()

                if np.size(subject_IDs) > 1:
                    logger.warning("MORE THAN 1 SUBJECT ID DETECTED IN GROUP " + group + "!! Labeling outputs with first ID")
            else:
                logger.warning("NO SUBJECT ID FIELD DETECTED IN GROUP " + group + " Labeling outputs with dummy subject ID")
                subject_IDs = ['']  # Trying empty subject ID

            allData.loc[group_filter, AcquisiParams.STIM_PRESENT] = True
            allData.loc[group_filter, AcquisiParams.STIM_PRESENT] = allData.loc[group_filter, AcquisiParams.STIM_PRESENT].astype(bool)

            refim_filter = allData[DataFormat.FORMAT_TYPE] == DataFormat.IMAGE
            qloc_filter = allData[DataFormat.FORMAT_TYPE] == DataFormat.QUERYLOC
            vidtype_filter = allData[DataFormat.FORMAT_TYPE] == DataFormat.VIDEO

            # While we're going to process by group, respect the folder structure used by the user here, and only group
            # and analyze things from the same group
            folder_groups = pd.unique(allData.loc[group_filter, AcquisiPaths.BASE_PATH]).tolist()

            # Use a nested dictionary to track the query status of all query locations; these will later be used
            # in conjuction with status tracked at the dataset level.
            all_query_status = dict()
            folder_display_dict = {}  # A dictionary to store our figure labels and associated filenames for easy saving later.

            # Load each modality
            for mode in modes_of_interest:

                all_query_status[mode] = dict()

                mode_filter = (allData[DataTags.MODALITY] == mode)


                # Find the control data, if any, in this group and mode, and load it.
                if control_loc == "folder" and any(control_folder_name == fold.name for fold in folder_groups):

                    control_folder_filter = allData[AcquisiPaths.BASE_PATH].apply(lambda ra: ra.name == control_folder_name)

                    cntl_slice_of_life = group_filter & control_folder_filter & mode_filter

                    data_vidnums = np.sort(allData.loc[cntl_slice_of_life & vidtype_filter, DataTags.VIDEO_ID].unique()).tolist()


                    for v, vidnum in enumerate(data_vidnums):

                        vidid_filter = allData[DataTags.VIDEO_ID] == vidnum

                        allData.loc[cntl_slice_of_life & vidid_filter & vidtype_filter, AcquisiParams.STIM_PRESENT] = False
                        control_path = allData.loc[cntl_slice_of_life & vidid_filter & vidtype_filter, AcquisiPaths.BASE_PATH].values[0]

                        # Actually load the control dataset.
                        pre_filter = (allData[PreAnalysisPipeline.GROUP_BY] == group) & \
                                     (allData[DataTags.MODALITY] == mode)
                        dataset, new_entries = initialize_and_load_dataset(control_path, vidnum, pre_filter, start_timestamp, allData,
                                                                           analysis_dat_format, stage=Stages.ANALYSIS)

                        if dataset is not None:
                            pass # Do something with control data? Nah, not yet probably...


                # Respect the users' folder structure. If things are in different folders, analyze them separately.
                for folder in folder_groups:

                    if folder.name == output_folder.name:
                        continue
                    if control_loc == "folder" and folder.name == control_folder_name:
                        continue # Don't reload control data.

                    result_path = obtain_analysis_output_path(folder, start_timestamp, analysis_params)

                    folder_filter = allData[AcquisiPaths.BASE_PATH] == folder
                    slice_of_life = group_filter & mode_filter & folder_filter


                    data_vidnums = np.sort(allData.loc[slice_of_life & vidtype_filter, DataTags.VIDEO_ID].unique()).tolist()

                    # Make data storage structures for each of our query location lists for checking which query points went into our analysis.
                    if not allData.loc[slice_of_life & qloc_filter].empty:
                        if DataTags.QUERYLOC not in allData.columns:
                            allData.loc[slice_of_life & qloc_filter, DataTags.QUERYLOC] = ""

                        query_loc_names = allData.loc[slice_of_life & qloc_filter, DataTags.QUERYLOC].unique().tolist()
                        for q, query_loc_name in enumerate(query_loc_names):
                            if len(query_loc_name) == 0:
                                query_loc_names[q] = " "
                            else:
                                query_loc_names[q] = query_loc_name.strip('_- ')
                    else:
                        query_loc_names = []


                    first = True
                    # If we detected query locations, then initialize this folder and mode with their metadata.
                    all_query_status[mode][folder] = [pd.DataFrame() for i in range((slice_of_life & qloc_filter).sum())]
                    auto_selected_values = pd.DataFrame(columns=query_loc_names)

                    # pb["maximum"] = len(data_vidnums)+1
                    # Load each dataset (delineated by different video numbers), normalize it, standardize it, etc.
                    for v, vidnum in enumerate(data_vidnums):

                        # pb["value"] = v
                        # Actually load the dataset, and all its metadata.
                        pre_filter = (allData[PreAnalysisPipeline.GROUP_BY] == group) & \
                                     (allData[DataTags.MODALITY] == mode)
                        dataset, new_entries = initialize_and_load_dataset(folder, vidnum, pre_filter, start_timestamp, allData,
                                                                                         analysis_dat_format, stage=Stages.ANALYSIS)

                        if dataset is not None:
                            # If we have new entries, and any of them are query locations, add them to our list of query locations.
                            # If the new entries include datasets, then add those to the database too.
                            if len(new_entries) > 0:

                                for ind, newbie in new_entries[new_entries[DataFormat.FORMAT_TYPE] == DataFormat.QUERYLOC].iterrows():
                                    query_loc_names.append(newbie[DataTags.QUERYLOC])
                                    all_query_status[mode][folder].append(pd.DataFrame())

                                # Add query status entries for each of the new subdatasets


                                # Update the database.
                                allData = pd.concat([allData, new_entries], ignore_index=True)

                                # Update the filters.
                                group_filter = allData[PreAnalysisPipeline.GROUP_BY] == group
                                mode_filter = allData[DataTags.MODALITY] == mode
                                folder_filter = allData[AcquisiPaths.BASE_PATH] == folder
                                refim_filter = allData[DataFormat.FORMAT_TYPE] == DataFormat.IMAGE
                                qloc_filter = allData[DataFormat.FORMAT_TYPE] == DataFormat.QUERYLOC
                                vidtype_filter = allData[DataFormat.FORMAT_TYPE] == DataFormat.VIDEO

                        else:
                            for q in range(len(all_query_status[mode][folder])):
                                all_query_status[mode][folder][q].loc[:, vidnum] = "Dataset Failed To Load"
                            logger.warning("Video number " + str(vidnum) + ": Dataset Failed To Load")

                        # Perform analyses on each query location set for each stimulus dataset.
                        for sub_dataset in dataset:
                            for q in range(len(sub_dataset.query_loc)):

                                logger.info("Processing query locs \"" + str(sub_dataset.metadata.get(AcquisiPaths.QUERYLOC_PATH, [Path()])[q].name) +
                                      "\" in dataset #" + str(vidnum) + " from the " + str(mode) + " modality in group "
                                      + str(group) + " and folder " + folder.name + "...")

                                '''
                                *** This section is where we do dataset summary. ***
                                '''
                                (sub_dataset.iORG_signals[q],
                                 sub_dataset.summarized_iORGs[q],
                                 sub_dataset.query_status[q],
                                 sub_dataset.query_loc[q],
                                 auto_detect_vals) = extract_n_refine_iorg_signals(sub_dataset, analysis_dat_format,#
                                                                                       query_loc=sub_dataset.query_loc[q],
                                                                                       query_loc_name=query_loc_names[q],
                                                                                       thread_pool=the_pool)


                                # If this is the first time a video of this mode and this folder is loaded, then initialize the query status dataframe
                                # Such that each row corresponds to the original coordinate locations based on the reference image.
                                # Also add to our auto-detection tracking dataframe.
                                if first:
                                    # The below maps each query loc (some coordinates) to a tuple, then forms those tuples into a list.
                                    all_query_status[mode][folder][q] = all_query_status[mode][folder][q].reindex(pd.MultiIndex.from_tuples(list(map(tuple, sub_dataset.query_loc[q]))), fill_value="Included")

                                    auto_detect_vals = pd.DataFrame.from_dict(auto_detect_vals, orient="index", columns=[query_loc_names[q]])
                                    auto_selected_values = auto_selected_values.combine_first(auto_detect_vals)

                            first = False

                            # Once we've extracted the iORG signals, remove the video and mask data as it's likely to have a large memory footprint.
                            sub_dataset.clear_video_data()

                    has_stim = allData.loc[:, AcquisiParams.STIM_PRESENT].astype(bool)
                    slice_of_life = group_filter & folder_filter & mode_filter
                    stim_datasets = allData.loc[slice_of_life & vidtype_filter & has_stim, AcquisiPaths.DATASET].tolist()
                    control_datasets = allData.loc[group_filter & mode_filter & vidtype_filter & ~has_stim, AcquisiPaths.DATASET].tolist()
                    stim_data_vidnums = allData.loc[slice_of_life & vidtype_filter & has_stim, DataTags.VIDEO_ID].unique().tolist()
                    control_data_vidnums = allData.loc[group_filter & mode_filter & vidtype_filter & ~has_stim, DataTags.VIDEO_ID].unique().tolist()

                    if not stim_datasets:
                        continue

                    result_cols = pd.MultiIndex.from_product([query_loc_names, list(pop_metric_tag_map.items())])
                    pop_iORG_result_datframe = pd.DataFrame(index=stim_data_vidnums, columns=result_cols)


                    # Determine if all stimulus data in this folder and mode has the same form and contents;
                    # if so, we can just process the control data *one* time, saving a lot of time.
                    # ALSO, we can perform an individual iORG analysis by combining a cells' iORGs across acquisitions
                    max_frmstamp = -1
                    min_frmstamp_rel_to_stim = 0
                    all_locs = None
                    all_timestamps = None
                    first_run = True
                    uniform_datasets = True
                    for d, dataset in enumerate(stim_datasets):
                        locs = dataset.query_loc.copy()
                        the_timestamps = dataset.stimtrain_frame_stamps
                        min_frmstamp_rel_to_stim = np.minimum(min_frmstamp_rel_to_stim, np.amin(dataset.framestamps-the_timestamps[0]) )
                        max_frmstamp = np.maximum(max_frmstamp, np.amax(dataset.framestamps))

                        if d != 0:
                            if np.all(all_timestamps.shape != the_timestamps.shape) and np.any(all_timestamps != the_timestamps):
                                logger.warning("Does not qualify for fast control processing: The stimulus timestamps do not match.")
                                uniform_datasets = False
                                break

                            if len(locs) == len(all_locs):
                                for l, the_locs in enumerate(locs):
                                    if np.all(the_locs.shape != all_locs[l].shape) and np.all(the_locs != all_locs[l]):
                                        logger.warning("Does not qualify for fast control processing: The query locations do not match.")
                                        uniform_datasets = False
                                        break
                                del the_locs
                            else:
                                logger.warning("Does not qualify for fast control processing: The number of query locations do not match.")
                                uniform_datasets = False
                                break
                        else:
                            all_locs = locs
                            all_timestamps = the_timestamps

                    for control_data in control_datasets:
                        max_frmstamp = np.maximum(max_frmstamp, np.amax(control_data.framestamps))

                    stim_iORG_summary = [None] * len(all_locs)
                    stim_pop_iORG_summary = [None] * len(all_locs)
                    stim_iORG_signals = None

                    control_iORG_summary = [None] * len(all_locs)
                    control_pop_iORG_summary_pooled = [None] * len(all_locs)
                    control_framestamps = [None] * len(all_locs)

                    if uniform_datasets:
                        stim_iORG_signals = [None] * len(all_locs)


                    # Load each dataset (delineated by different video numbers), and process it relative to the control data.
                    for v, stim_vidnum in enumerate(stim_data_vidnums):

                        vidid_filter = (allData[DataTags.VIDEO_ID] == stim_vidnum)

                        # Get the reference images and query locations and this video number, only for the mode and folder we want.
                        slice_of_life = group_filter & folder_filter & mode_filter & vidid_filter

                        # Grab the stim dataset associated with this video number.
                        stim_dataset = allData.loc[slice_of_life & vidtype_filter & has_stim, AcquisiPaths.DATASET].values[0]
                        control_query_status = [pd.DataFrame(columns=control_data_vidnums) for i in range(len(stim_dataset.iORG_signals))]

                        if not uniform_datasets or first_run:

                            # Some parameters require us to treat control datasets differently than stimulus datasets.
                            # For example, when using xor segmentation, we want to use the exact same area as the stimulus query points
                            # without doing xor again. So, we adjust them for control analysis.
                            control_dat_format_params = analysis_dat_format.copy()
                            if control_dat_format_params.get(Analysis.PARAMS, dict()).get(SegmentParams.NAME, dict()):
                                if control_dat_format_params.get(Analysis.PARAMS)[SegmentParams.NAME].get(SegmentParams.SHAPE) == "xor":
                                    control_dat_format_params.get(Analysis.PARAMS)[SegmentParams.NAME][SegmentParams.SHAPE] = "disk"
                                    control_dat_format_params.get(Analysis.PARAMS)[SegmentParams.NAME][SegmentParams.RADIUS] = 1

                            # Initialize these, even if we don't have them, so that they can be correctly handled for being
                            # None later.
                            control_iORG_signals = [None] * len(stim_dataset.query_loc)
                            control_iORG_summary = [None] * len(stim_dataset.query_loc)
                            control_pop_iORG_summary = [None] * len(stim_dataset.query_loc)
                            control_pop_iORG_summary_pooled = [None] * len(stim_dataset.query_loc)
                            control_framestamps = [None] * len(stim_dataset.query_loc)
                            control_framestamps_pooled = [None] * len(stim_dataset.query_loc)

                            first_run = False
                            # Only do the below if we have actual control datasets.
                            if control_datasets:

                                logger.info("Processing query files in control datasets for stim video " + str(
                                    stim_vidnum) + " from the " + str(mode) + " modality in group " + str(
                                    group) + " and folder " + folder.name + "...")

                                # Prep our control datasets for refilling
                                for cd, control_data in enumerate(control_datasets):
                                    control_data.iORG_signals = [None] * len(stim_dataset.query_loc)
                                    control_data.summarized_iORGs = [None] * len(stim_dataset.query_loc)
                                    control_data.query_loc = [None] * len(stim_dataset.query_loc)

                                # After we've processed all the control data with the parameters of the stimulus data, combine it
                                for q in range(len(stim_dataset.query_loc)):
                                    control_pop_iORG_summaries = np.full((len(control_datasets), max_frmstamp + 1), np.nan, dtype=np.float32)
                                    control_pop_iORG_N = np.full((len(control_datasets), max_frmstamp + 1), 0, dtype=np.int32)
                                    control_iORG_sigs = np.full((len(control_datasets), stim_dataset.query_loc[q].shape[0], max_frmstamp + 1), np.nan, dtype=np.float32)

                                    for cd, control_data in enumerate(control_datasets):

                                        # Use the control data, but the query locations and stimulus info from the stimulus data.
                                        (control_data.iORG_signals[q],
                                         control_data.summarized_iORGs[q],
                                         control_query_stat,
                                         control_data.query_loc[q], _) = extract_n_refine_iorg_signals(control_data,
                                                                                                    control_dat_format_params,
                                                                                                    query_loc=stim_dataset.query_loc[q],
                                                                                                    query_loc_name=query_loc_names[q],
                                                                                                    stimtrain_frame_stamps=stim_dataset.stimtrain_frame_stamps,
                                                                                                    thread_pool=the_pool)

                                        control_query_status[q].loc[:, cd] = control_query_stat

                                        # Align the framestamps relative to the earliest onset of all acquisitions. Needed in
                                        # situations where we extract multiple stimuli from one long video. Otherwise, does essentially nothing.
                                        # Do this only once, or we'll keep walking the framestamps to the left as a function of the number of query locations!!!
                                        if q == 0:
                                            offset = (stim_dataset.stimtrain_frame_stamps[0] + min_frmstamp_rel_to_stim)
                                            control_data.framestamps -= offset
                                            control_data.stimtrain_frame_stamps -= offset

                                        control_pop_iORG_N[cd, control_data.framestamps] = np.sum(np.isfinite(control_data.iORG_signals[q]), axis=0)
                                        control_iORG_sigs[cd, :, control_data.framestamps] = control_data.iORG_signals[q].T
                                        control_pop_iORG_summaries[cd, control_data.framestamps] = control_data.summarized_iORGs[q]

                                        # Wipe these immediately as they're not used again.
                                        control_data.iORG_signals[q] = None
                                        control_data.summarized_iORGs[q] = None

                                    if debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, False) \
                                        or indiv_sum_control == "subtraction_indiv" \
                                        or indiv_sum_control == "division_indiv":

                                        control_iORG_signals[q] = control_iORG_sigs
                                    else:
                                        control_iORG_signals[q] = None

                                    control_pop_iORG_summary[q] = control_pop_iORG_summaries
                                    control_framestamps[q] = []
                                    for r in range(control_pop_iORG_summary[q].shape[0]):
                                        control_framestamps[q].append(np.flatnonzero(np.isfinite(control_pop_iORG_summaries[r, :])))

                                    with warnings.catch_warnings():
                                        warnings.filterwarnings(action="ignore", message="invalid value encountered in divide")
                                        control_pop_iORG_summary_pooled[q] = np.nansum(control_pop_iORG_N * control_pop_iORG_summaries,
                                                                                       axis=0) / np.nansum(control_pop_iORG_N, axis=0)
                                        control_pop_iORG_summary_pooled[q][control_pop_iORG_summary_pooled[q] == 0] = np.nan  # If we don't have a value (e.g. its 0) then make it nan so it doesn't influence.

                                    control_framestamps_pooled[q] = np.flatnonzero(np.isfinite(control_pop_iORG_summary_pooled[q]))



                                    # First write the control data to a file.
                                    control_query_status[q].to_csv(result_path.joinpath(str(subject_IDs[0]) +"_"+folder.name +  "_" + str(mode) + "_query_loc_status_" +
                                                                query_loc_names[q] + "coords_controldata_"+ start_timestamp+".csv"))
                                del control_query_stat
                                del control_iORG_sigs
                                del control_query_status
                                del control_pop_iORG_N
                                del control_pop_iORG_summaries
                                gc.collect()

                        ''' *** Population iORG analyses here *** '''
                        for q in range(len(stim_dataset.query_loc)):
                            with warnings.catch_warnings():
                                warnings.filterwarnings(action="ignore", message="indexing past lexsort depth may impact performance.")
                                all_query_status[mode][folder][q].loc[:, stim_vidnum] = stim_dataset.query_status[q]

                            stim_pop_summary = np.full((max_frmstamp + 1,), np.nan, dtype=np.float32)
                            stim_framestamps = np.arange(max_frmstamp + 1)

                            # Align the framestamps relative to the earliest onset of all acquisitions. Needed in
                            # situations where we extract multiple stimuli from one long video. Otherwise, does essentially nothing.
                            # Do this only once, or we'll keep walking the framestamps to the left as a function of the number of query locations!!!
                            if q == 0:
                                offset = (stim_dataset.stimtrain_frame_stamps[0] + min_frmstamp_rel_to_stim)
                                stim_dataset.framestamps -= offset
                                stim_dataset.stimtrain_frame_stamps -= offset

                            stim_pop_summary[stim_dataset.framestamps] = stim_dataset.summarized_iORGs[q].flatten()

                            if pop_sum_control == "subtraction_pop" and control_datasets:
                                stim_dataset.summarized_iORGs[q] = stim_pop_summary - control_pop_iORG_summary_pooled[q]
                            elif pop_sum_control == "division_pop" and control_datasets:
                                stim_dataset.summarized_iORGs[q] = stim_pop_summary / control_pop_iORG_summary_pooled[q]
                            elif (pop_sum_control == "subtraction_indiv" and control_datasets) or (pop_sum_control == "division_indiv" and control_datasets):
                                logger.warning(f"Individual subtraction/division approaches are invalid for population iORGs. (Chose {pop_sum_control}) Changing to population variant.")
                                if pop_sum_control == "subtraction_indiv" and control_datasets:
                                    stim_dataset.summarized_iORGs[q] = stim_pop_summary - control_pop_iORG_summary_pooled[q]
                                elif pop_sum_control == "division_indiv" and control_datasets:
                                    stim_dataset.summarized_iORGs[q] = stim_pop_summary / control_pop_iORG_summary_pooled[q]
                            else:
                                stim_dataset.summarized_iORGs[q] = stim_pop_summary

                            ''' This section is for display of the above iORG summaries, as specified by the user. '''
                            # This shows all summaries overlapping.
                            if pop_overlap_params:

                                overlap_label = "Query file " + query_loc_names[q] + ": summarized using "+ pop_sum_method+ " of " +mode +" iORGs in "+folder.name
                                folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_pop_iORG_" + pop_sum_method + "_overlapping_" + query_loc_names[q] + "coords_" + start_timestamp] = overlap_label

                                display_iORG_pop_summary(stim_framestamps, stim_pop_summary, stim_dataset.summarized_iORGs[q], stim_vidnum,
                                                         control_framestamps[q], control_pop_iORG_summary[q], control_data_vidnums,
                                                         control_framestamps_pooled[q], control_pop_iORG_summary_pooled[q],
                                                         stim_dataset.stimtrain_frame_stamps,
                                                         stim_dataset.framerate, pop_sum_method, pop_sum_control, overlap_label, pop_overlap_params)
                                 

                            # This shows all summaries in temporal sequence.
                            if pop_seq_params:
                                num_in_seq = pop_seq_params.get(DisplayParams.NUM_IN_SEQ, 0)
                                ax_params = pop_seq_params.get(DisplayParams.AXES, dict())
                                xlimits = (ax_params.get(DisplayParams.XMIN, None), ax_params.get(DisplayParams.XMAX, None))
                                ylimits = (ax_params.get(DisplayParams.YMIN, None), ax_params.get(DisplayParams.YMAX, None))

                                vidnum_seq = np.array(stim_data_vidnums).astype(np.int32)
                                vidnum_seq -= vidnum_seq[0]
                                # Go through all our video numbers until they're in a sequence we can work with.
                                while np.any(vidnum_seq>num_in_seq):
                                    vidnum_seq[vidnum_seq>num_in_seq] -= np.amin(vidnum_seq[vidnum_seq>num_in_seq])

                                seq_row = int(np.ceil(num_in_seq/5))

                                if pop_seq_params.get(DisplayParams.DISP_STIMULUS, True):
                                    seq_stim_label = "Query file " + query_loc_names[q] + ": Stimulus iORG temporal sequence of " +mode +" iORGs in "+folder.name
                                    folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_pop_iORG_" + pop_sum_method + "_sequential_stim_only_" + query_loc_names[q] + "coords_" + start_timestamp] = seq_stim_label

                                    display_iORG_pop_summary_seq(stim_framestamps, stim_pop_summary, vidnum_seq[v], stim_dataset.stimtrain_frame_stamps,
                                                                 stim_dataset.framerate, pop_sum_method, seq_stim_label,
                                                                 pop_seq_params)
                                     

                                if pop_seq_params.get(DisplayParams.DISP_RELATIVE, True):
                                    seq_rel_label = "Query file " + query_loc_names[q] + "Stimulus relative to control iORG via " + pop_sum_control +" temporal sequence"
                                    folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_pop_iORG_" + pop_sum_method + "_sequential_relative_" + query_loc_names[q] + "coords_" + start_timestamp] = seq_rel_label

                                    display_iORG_pop_summary_seq(stim_framestamps, stim_dataset.summarized_iORGs[q], vidnum_seq[v],
                                                                 stim_dataset.stimtrain_frame_stamps,
                                                                 stim_dataset.framerate, pop_sum_method, seq_rel_label,
                                                                 pop_seq_params)
                                     

                            poststim_frms = np.arange(start=stim_dataset.stimtrain_frame_stamps[0], stop=stim_dataset.stimtrain_frame_stamps[2], step=1, dtype=int)

                            metrics_res = iORG_signal_metrics(stim_dataset.summarized_iORGs[q][stim_dataset.framestamps], stim_dataset.framestamps,
                                                              stim_dataset.framerate, poststim_frms, pop_metric_params, the_pool)

                            for key, value in metrics_res.items():
                                if key in MetricParams and key in pop_metric_tag_map:
                                    pop_iORG_result_datframe.loc[stim_vidnum, (query_loc_names[q], pop_metric_tag_map[key])] = value[0]


                    ''' *** Average all stimulus population iORGs, and do individual cone analyses *** '''
                    indiv_iORG_result =[None] * len(all_locs)
                    for q in range(len(all_locs)):

                        indiv_iORG_result[q] = pd.DataFrame(index=all_query_status[mode][folder][q].index, columns=list(indiv_metric_tag_map.values()))

                        stim_pop_iORG_summaries = np.full((len(stim_datasets), max_frmstamp + 1), np.nan, dtype=np.float32)
                        stim_pop_iORG_N = np.full((len(stim_datasets), max_frmstamp + 1), 0, dtype=np.uint32)
                        stimtrain = [None] * len(stim_datasets)

                        pooled_framerate = np.full((len(stim_datasets),), np.nan)
                        finite_iORG_frmstmp = np.arange(max_frmstamp + 1)


                        if uniform_datasets:
                            stim_iORG_signals[q] = np.full((len(stim_datasets), stim_datasets[0].query_loc[q].shape[0], max_frmstamp + 1), np.nan, dtype=np.float32)
                            stim_iORG_summary[q] = np.full((stim_datasets[0].query_loc[q].shape[0], max_frmstamp + 1), np.nan, dtype=np.float32)

                        for d, stim_dataset in enumerate(stim_datasets):
                            pooled_framerate[d] = stim_dataset.framerate
                            stimtrain[d] = stim_dataset.stimtrain_frame_stamps
                            stim_pop_iORG_N[d, stim_dataset.framestamps] = np.nansum(np.isfinite(stim_dataset.iORG_signals[q]), axis=0)
                            stim_pop_iORG_summaries[d, :] = stim_dataset.summarized_iORGs[q]

                            ''' Clean up old data so that we minimize our memory footprint '''
                            stim_dataset.summarized_iORGs[q] = []
                            # If all stimulus datasets are uniform,
                            # we can also summarize individual iORGs by combining a cells' iORGs across acquisitions.
                            if uniform_datasets:
                                stim_iORG_signals[q][d, :, stim_dataset.framestamps] = stim_dataset.iORG_signals[q].T

                            if analysis_params.get(Analysis.OUTPUT_INDIV_STANDARDIZED_ORGS, False):
                                result_datafolder = result_path.joinpath("iORG_Data")
                                result_datafolder.mkdir(parents=True, exist_ok=True)

                                sigout = pd.DataFrame(stim_dataset.iORG_signals[q], index=all_query_status[mode][folder][q].index, columns=stim_dataset.framestamps/stim_dataset.framerate)
                                sigout.to_csv(result_datafolder.joinpath(str(subject_IDs[0]) + "_" + folder.name + "_" + mode +
                                                                 "_vid_" + stim_data_vidnums[d] +"_" + query_loc_names[q] +"_coords_" + start_timestamp + "_iORGs.csv"),
                                              index_label=["X", "Y"])

                                del sigout
                                gc.collect()

                            ''' Clean up old data so that we minimize our memory footprint '''
                            stim_dataset.iORG_signals[q] = []

                        gc.collect()
                        pooled_framerate = np.unique(pooled_framerate)
                        if len(pooled_framerate) != 1:
                            logger.warning("The framerate of the iORGs analyzed in "+folder.name + " is inconsistent: ("+str(pooled_framerate)+"). Pooled results may be incorrect.")
                            pooled_framerate = pooled_framerate[0]
                        if not np.isscalar(pooled_framerate):
                            pooled_framerate = pooled_framerate[0]

                        stimtrain = np.unique(pd.DataFrame(stimtrain).values.astype(np.int32), axis=0)
                        if stimtrain.shape[0] != 1:
                            logger.warning("The stimulus frame train of the iORGs analyzed in " + folder.name + " is inconsistent! Pooled results may be incorrect.")

                        largest_prestim = np.argmax(stimtrain, axis=0)
                        stimtrain = stimtrain[largest_prestim[0],:]

                        # Debug - to look at individual cell raw traces.
                        if debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, False):
                            if debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, "all") == "all":
                                cell_inds = range(stim_iORG_signals[q].shape[1])
                            else:
                                cell_inds = debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, 0)

                            for c in cell_inds:
                                overlap_label = "Debug: View stdz " + mode + " iORGs in " + folder.name + " signals for cell: "+str(c)+ " at: " + str(stim_datasets[0].query_loc[q][c,:])
                                if len(cell_inds) < 10:
                                    folder_display_dict[query_loc_names[q] + "_stdz_" + mode + "_iORGs_" + folder.name + "_" + str(c) + "_at_" + str(stim_datasets[0].query_loc[q][c, :])] = overlap_label

                                if np.any(np.isfinite(stim_iORG_signals[q][:, c, :])):

                                    if debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, False):
                                        if control_iORG_signals[q] is not None:
                                            display_iORGs(finite_iORG_frmstmp, stim_iORG_signals[q][:, c, :], stim_data_vidnums,
                                                          finite_iORG_frmstmp, control_iORG_signals[q][:, c, :], control_data_vidnums,
                                                          image=stim_datasets[0].avg_image_data, cell_loc=stim_datasets[0].query_loc[q][c,:],
                                                          stim_delivery_frms = stimtrain, framerate = pooled_framerate,
                                                          figure_label = overlap_label, params = debug_params, data_color = debug_params.get('axes',{}).get('cmap', 'viridis'))
                                        else:
                                            display_iORGs(finite_iORG_frmstmp, stim_iORG_signals[q][:, c, :], stim_data_vidnums,
                                                          image=stim_datasets[0].avg_image_data, cell_loc=stim_datasets[0].query_loc[q][c,:],
                                                          stim_delivery_frms = stimtrain, framerate = pooled_framerate,
                                                          figure_label = overlap_label, params = debug_params, data_color = debug_params.get('axes',{}).get('cmap', 'viridis'))

                                        if len(cell_inds) > 10:
                                            plt.show(block=False)
                                            plt.waitforbuttonpress()
                                            plt.close()

                                        display_segmentation(res_path= result_path, subject_ID = subject_IDs[0], vidnums = stim_data_vidnums, data = stim_datasets, cell_loc= stim_datasets[0].query_loc[q][c, :],
                                                             seg_radius=3, cone_idx=c, stim_flag="stim")
                                        """
                                        (result_path, subject_ID, vidnums, data, cell_loc, seg_radius, cone_idx="", stim_flag="")
                                        cell_loc = stim_datasets[0].query_loc[q][c, :]
                                        subject_ID = subject_IDs[0]
                                        seg_radius=[SegmentParams.RADIUS]
                                        stim_flag = 1
                                        cone_idx = c
                                        i=0
                                        """

                        ''' *** Pool the summarized population iORGs *** '''
                        with warnings.catch_warnings():
                            warnings.filterwarnings(action="ignore", message="invalid value encountered in divide")
                            nandata = np.all(np.isnan(stim_pop_iORG_summaries), axis=0)

                            stim_pop_iORG_summary[q] = np.nansum(stim_pop_iORG_N * stim_pop_iORG_summaries,axis=0) / np.nansum(stim_pop_iORG_N, axis=0)
                            stim_pop_iORG_summary[q][nandata] = np.nan

                        if analysis_params.get(Analysis.OUTPUT_SUMPOP_ORGS, False):
                            result_datafolder = result_path.joinpath("iORG_Data")
                            result_datafolder.mkdir(parents=True, exist_ok=True)

                            pop_iORG_summary = pd.DataFrame(np.concatenate((stim_pop_iORG_summaries, stim_pop_iORG_summary[q][None,:]), axis=0),
                                                            index=stim_data_vidnums+["Pooled"], columns=finite_iORG_frmstmp/pooled_framerate)
                            pop_iORG_summary.to_csv(result_datafolder.joinpath(str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_pop_sum_iORG_" + pop_sum_method + "_"
                                                                               + start_timestamp + ".csv"), index_label="Video Number")
                            del pop_iORG_summary

                        all_poststim_frms = np.arange(start=stim_dataset.stimtrain_frame_stamps[0], stop=stim_dataset.stimtrain_frame_stamps[2], step=1, dtype=int)

                        metrics_res = iORG_signal_metrics(stim_pop_iORG_summary[q], finite_iORG_frmstmp,
                                                          pooled_framerate, all_poststim_frms, pop_metric_params,
                                                          the_pool)

                        for key, value in metrics_res.items():
                            if key in MetricParams and key in pop_metric_tag_map:
                                pop_iORG_result_datframe.loc["Pooled", (query_loc_names[q], pop_metric_tag_map[key])] = value[0]

                        ''' *** Display the pooled population data *** '''
                        if pop_overlap_params.get(DisplayParams.DISP_POOLED, False):
                            overlap_label = "Pooled data summarized with " + pop_sum_method + " of " + mode + " iORGs in " + folder.name
                            folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_pooled_pop_iORG_" + pop_sum_method + "_" + start_timestamp] = overlap_label

                            conf_interval = t.ppf(0.95, stim_pop_iORG_summaries.shape[0]-1) * np.nanstd(stim_pop_iORG_summaries,axis=0) / np.sqrt(stim_pop_iORG_summaries.shape[0])

                            display_iORG_pop_summary(finite_iORG_frmstmp, stim_pop_iORG_summary[q], stim_error=conf_interval, stim_vidnum=query_loc_names[q],
                                                     stim_delivery_frms=stimtrain, framerate=pooled_framerate, sum_method=pop_sum_method, sum_control=pop_sum_control,
                                                     figure_label=overlap_label, params=pop_overlap_params)

                            ''' *** Annotate the pooled population data *** '''
                            if pop_overlap_params.get(DisplayParams.DISP_ANNOTATIONS, True):
                                linecolor = plt.gca().findobj(lambda obj: obj.get_label() == query_loc_names[q] and isinstance(obj, Line2D) )[0].get_color()

                                desired_prestim_frms, desired_poststim_frms = _determine_pre_n_post_stim_frms(pop_metric_params, all_poststim_frms[0],
                                                                                                              stim_dataset.framerate)
                                # Find the indexes of the framestamps corresponding to the analyzed pre and post stim frames;
                                prestim_idx = np.flatnonzero(np.isin(finite_iORG_frmstmp, desired_prestim_frms))
                                poststim_idx = np.flatnonzero(np.isin(finite_iORG_frmstmp, desired_poststim_frms))

                                for metric, value in metrics_res.items():
                                    match metric:
                                        case MetricParams.AUR:
                                            aurrange = finite_iORG_frmstmp[poststim_idx] / pooled_framerate
                                            prestim_val = np.nanmedian(stim_pop_iORG_summary[q][prestim_idx])

                                            plt.gca().fill_between(aurrange, stim_pop_iORG_summary[q][poststim_idx],
                                                                   np.full_like(stim_pop_iORG_summary[q][poststim_idx], prestim_val),
                                                                   facecolor=linecolor, alpha=0.5, label=query_loc_names[q])
                                            plt.gca().annotate(f"AUR:\n{value[0]: .2f}",
                                                               (aurrange[0] + (aurrange[-1] - aurrange[0]) / 2.0, np.nanmax(stim_pop_iORG_summary[q][poststim_idx]) / 2.0),
                                                               bbox=dict(boxstyle="square", lw=0, fc=(1, 1, 1, 0.4)),
                                                               color=linecolor,
                                                               horizontalalignment="center", verticalalignment="center",
                                                               multialignment="center", weight="bold", label=query_loc_names[q])

                                        case MetricParams.AMPLITUDE:
                                            prestim_val = np.nanmedian( stim_pop_iORG_summary[q][prestim_idx])
                                            poststim_val = np.nanquantile( stim_pop_iORG_summary[q][poststim_idx],  [0.99]).flatten()
                                            prestim_start = finite_iORG_frmstmp[desired_prestim_frms[0]]

                                            midline = (prestim_start + (stimtrain[0]-prestim_start)/2) / pooled_framerate
                                            impl_time = (stimtrain[0] / pooled_framerate) + metrics_res.get(MetricParams.AMP_IMPLICIT_TIME)

                                            plt.gca().hlines(prestim_val,
                                                             prestim_start/ pooled_framerate,
                                                             (stimtrain[0] / pooled_framerate),
                                                             colors=linecolor, alpha=0.5, capstyle="round", label=query_loc_names[q])
                                            plt.gca().vlines(midline,
                                                             prestim_val,
                                                             poststim_val,
                                                             colors=linecolor, alpha=0.5, capstyle="round", label=query_loc_names[q])
                                            plt.gca().hlines(poststim_val,
                                                             midline,
                                                             impl_time,
                                                             colors=linecolor, alpha=0.5, capstyle="round", label=query_loc_names[q])
                                            plt.gca().annotate(f"Amplitude:\n{value[0]: .2f} "+pop_sum_method, xy=(midline, prestim_val+value/2),
                                                               xytext=(prestim_start/ pooled_framerate, prestim_val+value[0]/2),
                                                               horizontalalignment="right", verticalalignment="center", multialignment="center", weight="bold",
                                                               color=linecolor, label=query_loc_names[q],
                                                               bbox=dict(boxstyle="square", lw=0, fc=(1, 1, 1, 0.7)),
                                                               arrowprops=dict(arrowstyle="-",color=linecolor, alpha=0.7))

                                        case MetricParams.AMP_IMPLICIT_TIME:

                                            lims = plt.gca().get_ylim()
                                            ypos = (lims[1]-lims[0]) * 0.9 + lims[0]
                                            plt.gca().annotate(f"Implicit Time:\n{value[0]: .2f}s",
                                                               xy=(impl_time, poststim_val),
                                                               xytext=(impl_time, ypos),
                                                               horizontalalignment="center", verticalalignment="top", multialignment="center", weight="bold",
                                                               color=linecolor,
                                                               bbox=dict(boxstyle="square", lw=0, fc=(1, 1, 1, 0.7)),
                                                               arrowprops=dict(arrowstyle="-", color=linecolor, alpha=0.7),
                                                               label=query_loc_names[q])
                                        case MetricParams.HALFAMP_IMPLICIT_TIME:
                                            lims = plt.gca().get_ylim()
                                            ypos = (lims[1] - lims[0]) * 0.8 + lims[0]
                                            halfamp_impl_time = (stimtrain[0] / pooled_framerate) + metrics_res.get(MetricParams.HALFAMP_IMPLICIT_TIME)

                                            plt.gca().annotate(f"Halfamp Implicit Time:\n{value[0]: .2f}s",
                                                               xy=(halfamp_impl_time, prestim_val+metrics_res.get(MetricParams.AMPLITUDE)/2),
                                                               xytext=(halfamp_impl_time, ypos),
                                                               horizontalalignment="center", verticalalignment="top", multialignment="center", weight="bold",
                                                               color=linecolor,
                                                               bbox=dict(boxstyle="square", lw=0, fc=(1, 1, 1, 0.7)),
                                                               arrowprops=dict(arrowstyle="-", color=linecolor, alpha=0.7),
                                                               label=query_loc_names[q])

                            ''' *** If requested, display the pooled population data for cross-group comparisons *** '''
                            if pop_overlap_params.get(DisplayParams.CROSS_GROUP, False):
                                group_overlap_label = "Pooled data summarized with " + pop_sum_method + " of " + mode + " iORGs"
                                group_display_dict[ "group_summary_of_"+ mode + "_pooled_pop_iORG_" + pop_sum_method + "_" + start_timestamp] = group_overlap_label

                                display_iORG_pop_summary(finite_iORG_frmstmp, stim_pop_iORG_summary[q],
                                                         stim_error=conf_interval, stim_vidnum=group+"_"+ folder.name +"_"+query_loc_names[q],
                                                         stim_delivery_frms=stimtrain, framerate=pooled_framerate,
                                                         sum_method=pop_sum_method, sum_control=pop_sum_control,
                                                         figure_label=group_overlap_label, params=pop_overlap_params)

                             

                            if pop_sum_control !=  "none":
                                plt.title("Pooled "+ pop_sum_method.upper() +" iORGs relative\nto control iORG via " + pop_sum_control)
                            else:
                                plt.title("Pooled " + pop_sum_method.upper() + " iORGs. (No control)")

                        # If we have a uniform dataset, summarize each cell's iORG too.
                        ''' ******** Individual iORG analyses start here ******** '''
                        if uniform_datasets:
                            all_frmstmp = np.arange(max_frmstamp + 1)

                            if indiv_overlap_params:
                                if indiv_overlap_params.get(DisplayParams.DISP_STIMULUS, False) or \
                                        indiv_overlap_params.get(DisplayParams.DISP_CONTROL, False) or \
                                        indiv_overlap_params.get(DisplayParams.DISP_RELATIVE, False):
                                    overlap_label = "Individual-Cell iORGs summarized with " + indiv_sum_method + " of " + mode + " iORGs in " + folder.name
                                    folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_indiv_iORG_" + indiv_sum_method + "_overlapping_" + start_timestamp] = overlap_label

                            all_tot_sig = np.nansum(np.any(np.isfinite(stim_iORG_signals[q]), axis=2), axis=0)
                            viable_sig = all_tot_sig >= indiv_sum_params.get(SummaryParams.INDIV_CUTOFF, 5)

                            with warnings.catch_warnings():
                                warnings.filterwarnings(action="ignore", message="indexing past lexsort depth may impact performance.")

                                all_query_status[mode][folder][q].loc[:, "Num Viable iORGs"] = all_tot_sig
                                all_query_status[mode][folder][q].loc[:, "Viable for single-cell summary?"] = viable_sig

                            # If they're not viable, nan them.
                            stim_iORG_signals[q][:, np.where(~viable_sig), :] = np.nan

                            if indiv_drop_extrema:
                                desired_prestim_frms, desired_poststim_frms = _determine_pre_n_post_stim_frms(pop_metric_params, all_poststim_frms[0],
                                                                                                              stim_dataset.framerate)
                                # Find the indexes of the framestamps corresponding to the analyzed pre and post stim frames;
                                prestim_idx = np.flatnonzero(np.isin(finite_iORG_frmstmp, desired_prestim_frms))
                                poststim_idx = np.flatnonzero(np.isin(finite_iORG_frmstmp, desired_prestim_frms))

                                # Try and detect signals that do and do not respond from a given trial.
                                squared_sigs = np.square(stim_iORG_signals[q][:, :, :])
                                prestim_avg_nrg = np.nanmean(squared_sigs[:, :, prestim_idx], axis=2)
                                poststim_avg_nrg = np.nanmean(squared_sigs[:, :, poststim_idx], axis=2)

                                log_nrg_change = np.log10(poststim_avg_nrg) - np.log10(prestim_avg_nrg)
                                if len(indiv_drop_extrema) == 1:
                                    low_resp = np.nanquantile(log_nrg_change, indiv_drop_extrema[0], axis=0)
                                    stim_iORG_signals[q][log_nrg_change <= low_resp, :] = np.nan
                                elif len(indiv_drop_extrema) == 2:
                                    low_resp = np.nanquantile(log_nrg_change, indiv_drop_extrema[0], axis=0)
                                    high_resp = np.nanquantile(log_nrg_change, indiv_drop_extrema[1], axis=0)
                                else:

                                    stim_iORG_signals[q][log_nrg_change <= low_resp & log_nrg_change >=high_resp, :] = np.nan


                            allcell_stim_iORG_summary, _ = summarize_iORG_signals(stim_iORG_signals[q], all_frmstmp,
                                                                          summary_method=indiv_sum_method,
                                                                          window_size=indiv_sum_window,
                                                                          pool=the_pool)

                            # Add correlation function here
                            # iORG_corr, iORG_corr_p_val = iORG_signal_correlation(allcell_stim_iORG_summary, allcell_control_iORG_summary, poststim_frms)
                            #
                            # plt.hist(iORG_corr, bins=20)
                            # plt.title('iORG Pearson R')
                            # plt.xlabel('Pearson R')
                            # plt.ylabel('Frequency')
                            # plt.show(block=True)
                            #
                            # display_iORGs(finite_iORG_frmstmp, stim_iORG_signals[q][:, c, :], stim_data_vidnums,
                            #               finite_iORG_frmstmp, control_iORG_signals[q][:, c, :], control_data_vidnums,
                            #               image=stim_datasets[0].avg_image_data,
                            #               cell_loc=stim_datasets[0].query_loc[q][c, :],
                            #               stim_delivery_frms=stimtrain, framerate=pooled_framerate,
                            #               figure_label=overlap_label, params=debug_params,
                            #               data_color=debug_params.get('axes', {}).get('cmap', 'viridis'))

                            # Calculate the relativized individual cell iORGs
                            if indiv_sum_control == "subtraction_pop" and control_datasets:
                                stim_iORG_summary[q] = allcell_stim_iORG_summary - np.repeat(control_pop_iORG_summary_pooled[q][None, :], allcell_stim_iORG_summary.shape[0], axis=0)
                            elif indiv_sum_control == "division_pop" and control_datasets:
                                stim_iORG_summary[q] = allcell_stim_iORG_summary / np.repeat(control_pop_iORG_summary_pooled[q][None, :], allcell_stim_iORG_summary.shape[0], axis=0)
                            if indiv_sum_control == "subtraction_indiv" and control_datasets:
                                control_iORG_signals[q][:, np.where(~viable_sig), :] = np.nan
                                allcell_control_iORG_summary, _ = summarize_iORG_signals(control_iORG_signals[q],
                                                                                         all_frmstmp,
                                                                                         summary_method=indiv_sum_method,
                                                                                         window_size=indiv_sum_window,
                                                                                         pool=the_pool)

                                stim_iORG_summary[q] = allcell_stim_iORG_summary - allcell_control_iORG_summary

                            elif indiv_sum_control == "division_indiv" and control_datasets:
                                control_iORG_signals[q][:, np.where(~viable_sig), :] = np.nan
                                allcell_control_iORG_summary, _ = summarize_iORG_signals(control_iORG_signals[q],
                                                                                         all_frmstmp,
                                                                                         summary_method=indiv_sum_method,
                                                                                         window_size=indiv_sum_window,
                                                                                         pool=the_pool)

                                stim_iORG_summary[q] = allcell_stim_iORG_summary / allcell_control_iORG_summary

                            else:
                                stim_iORG_summary[q] = allcell_stim_iORG_summary


                            ''' *** Display individual iORG summaries  *** '''
                            if indiv_overlap_params:
                                if indiv_overlap_params.get(DisplayParams.DISP_STIMULUS, False) or \
                                        indiv_overlap_params.get(DisplayParams.DISP_CONTROL, False) or \
                                        indiv_overlap_params.get(DisplayParams.DISP_RELATIVE, False):


                                    if control_datasets:
                                        display_iORG_pop_summary(all_frmstmp, allcell_stim_iORG_summary,
                                                                 stim_iORG_summary[q], None,
                                                                 all_frmstmp,
                                                                 control_pop_iORG_summary_pooled[q][np.newaxis, :],
                                                                 stim_delivery_frms=stimtrain,
                                                                 framerate=pooled_framerate,
                                                                 sum_method=indiv_sum_method,
                                                                 sum_control=indiv_sum_control,
                                                                 figure_label=overlap_label,
                                                                 params=indiv_overlap_params)
                                    else:
                                        display_iORG_pop_summary(all_frmstmp, allcell_stim_iORG_summary,
                                                                 stim_iORG_summary[q], None,
                                                                 all_frmstmp,
                                                                 control_pop_iORG_summary_pooled[q][np.newaxis, :],
                                                                 stim_delivery_frms=stimtrain,
                                                                 framerate=pooled_framerate,
                                                                 sum_method=indiv_sum_method,
                                                                 sum_control=indiv_sum_control,
                                                                 figure_label=overlap_label,
                                                                 params=indiv_overlap_params)

                            # Debug - to look at individual cell raw traces.
                            if debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, False):
                                if debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, "all") == "all":
                                    cell_inds = range(stim_iORG_signals[q].shape[1])
                                else:
                                    cell_inds = debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, 0)

                                for c in cell_inds:
                                    overlap_label = "Debug: View stdz " + mode + " iORGs in " + folder.name + " signals for cell: " + str(c) + " at: " + str(stim_datasets[0].query_loc[q][c, :])
                                    if len(cell_inds) < 10:
                                        folder_display_dict[query_loc_names[q] + "_stdz_" + mode + "_iORGs_" + folder.name + "_" + str(c) + "_at_" + str(stim_datasets[0].query_loc[q][c, :])] = overlap_label

                                    if np.any(np.isfinite(stim_iORG_signals[q][:, c, :])):

                                        if debug_params.get(DebugParams.PLOT_INDIV_STANDARDIZED_ORGS, False):
                                            if control_iORG_signals[q] is not None:
                                                display_iORGs(finite_iORG_frmstmp, stim_iORG_signals[q][:, c, :],
                                                              query_loc_names[q],
                                                              finite_iORG_frmstmp, control_iORG_signals[q][:, c, :],
                                                              control_data_vidnums,
                                                              image=stim_datasets[0].avg_image_data,
                                                              cell_loc=stim_datasets[0].query_loc[q][c, :],
                                                              stim_delivery_frms=stimtrain, framerate=pooled_framerate,
                                                              figure_label=overlap_label, params=debug_params)
                                                plt.subplot(1, 3, 2)
                                                plt.plot(all_frmstmp / pooled_framerate, allcell_stim_iORG_summary[c, :],
                                                         'k--', linewidth=4)
                                            else:
                                                display_iORGs(finite_iORG_frmstmp, stim_iORG_signals[q][:, c, :],
                                                              query_loc_names[q],
                                                              image=stim_datasets[0].avg_image_data,
                                                              cell_loc=stim_datasets[0].query_loc[q][c, :],
                                                              stim_delivery_frms=stimtrain, framerate=pooled_framerate,
                                                              figure_label=overlap_label, params=debug_params)
                                                plt.subplot(1, 2, 2)
                                                plt.plot(all_frmstmp / pooled_framerate, allcell_stim_iORG_summary[c, :],
                                                         'k--', linewidth=4)


                                        if len(cell_inds) > 10:
                                            plt.show(block=False)
                                            plt.waitforbuttonpress()
                                            plt.close()

                            if analysis_params.get(Analysis.OUTPUT_SUM_INDIV_ORGS, False):
                                result_datafolder = result_path.joinpath("iORG_Data")
                                result_datafolder.mkdir(parents=True, exist_ok=True)

                                sigout = pd.DataFrame(stim_iORG_summary[q], index=all_query_status[mode][folder][q].index, columns=all_frmstmp/pooled_framerate)
                                sigout.to_csv(result_datafolder.joinpath(str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_indiv_sum_iORG_" + indiv_sum_method + "_"
                                                                               + start_timestamp + ".csv"),
                                                    index_label=["X", "Y"])

                                del sigout
                                gc.collect()

                            all_poststim_frms = np.arange(start=stim_dataset.stimtrain_frame_stamps[0],
                                                          stop=stim_dataset.stimtrain_frame_stamps[2], step=1,
                                                          dtype=int)

                            metrics_res = iORG_signal_metrics(stim_iORG_summary[q], all_frmstmp,
                                                              pooled_framerate, all_poststim_frms, indiv_metric_params, the_pool)

                            with warnings.catch_warnings():
                                warnings.filterwarnings(action="ignore", message="indexing past lexsort depth may impact performance.")

                                for key, value in metrics_res.items():
                                    if key in MetricParams and key in indiv_metric_tag_map:
                                        indiv_iORG_result[q].loc[:, indiv_metric_tag_map[key]] = value


                            # if indiv_overlap_params:
                            #     plt.show(block=False)
                            indiv_respath = result_path.joinpath(str(subject_IDs[0]) +"_"+folder.name + "_" + mode + "_indiv_summary_"+ indiv_sum_method +"_metrics_" + query_loc_names[q] + "coords_" +start_timestamp+".csv")

                            if indiv_summary.get(DisplayParams.HISTOGRAM):

                                overlap_label = "Individual-Cell iORGs metric histograms\nfrom " + mode + " iORGs in " + folder.name
                                folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_indiv_iORG_" + indiv_sum_method + "_metric_histograms_" + start_timestamp] = overlap_label

                                display_iORG_summary_histogram(indiv_iORG_result[q], indiv_metric_tag_map.values(), False, query_loc_names[q],
                                                               overlap_label, indiv_summary)
                                plt.suptitle(overlap_label)

                                ''' *** If requested, display the data for cross-group comparisons *** '''
                                if indiv_summary.get(DisplayParams.CROSS_GROUP, False):
                                    group_overlap_label = "Individual-Cell iORGs metric histograms\nfrom " + mode + " iORGs"
                                    group_display_dict["group_summary_of_" + mode + "_indiv_iORG_" + indiv_sum_method + "_metric_histograms_" + start_timestamp] = group_overlap_label

                                    display_iORG_summary_histogram(indiv_iORG_result[q], indiv_metric_tag_map.values(), False,
                                                                   group+"_"+ folder.name +"_"+query_loc_names[q],
                                                                   group_overlap_label, indiv_summary)
                                    plt.suptitle(overlap_label)

                            if indiv_summary.get(DisplayParams.CUMULATIVE_HISTOGRAM):
                                overlap_label = "Individual-Cell iORGs metric cumulative histograms\nfrom " + mode + " iORGs in " + folder.name
                                folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_indiv_iORG_" + indiv_sum_method + "_metric_cumul_histograms_" + start_timestamp] = overlap_label

                                display_iORG_summary_histogram(indiv_iORG_result[q], indiv_metric_tag_map.values(), True, query_loc_names[q],
                                                               overlap_label, indiv_summary)
                                plt.suptitle(overlap_label)

                                ''' *** If requested, display the data for cross-group comparisons *** '''
                                if indiv_summary.get(DisplayParams.CROSS_GROUP, False):
                                    group_overlap_label = "Individual-Cell iORGs metric cumulative histograms\nfrom " + mode + " iORGs"
                                    group_display_dict["group_summary_of_" + mode + "_indiv_iORG_" + indiv_sum_method + "_metric_cumul_histograms_" + start_timestamp] = group_overlap_label

                                    display_iORG_summary_histogram(indiv_iORG_result[q], indiv_metric_tag_map.values(), True,
                                                                   group+"_"+ folder.name +"_"+query_loc_names[q],
                                                                   group_overlap_label, indiv_summary)
                                    plt.suptitle(overlap_label)

                            if indiv_summary.get(DisplayParams.MAP_OVERLAY):
                                ax_params = indiv_summary.get(DisplayParams.AXES, dict())

                                for metric in indiv_metric_tag_map.values():
                                    if indiv_iORG_result[q].loc[:, metric].count() != 0:
                                        label = "Individual iORG "+metric+" from " + mode + "\nusing query locations " + query_loc_names[q] + " in " + folder.name
                                        folder_display_dict[str(subject_IDs[0]) + "_" + folder.name + "_" + mode + "_indiv_iORG_" + indiv_sum_method + "_" + metric + "_overlay_" + query_loc_names[q] + "_" + start_timestamp] = label

                                        refim = allData.loc[group_filter & folder_filter & mode_filter & refim_filter, AcquisiPaths.DATA_PATH].values[0]

                                        metric_res = indiv_iORG_result[q].loc[:, metric].values.astype(float)
                                        coords = np.array(indiv_iORG_result[q].loc[:, metric].index.to_list())

                                        display_iORG_summary_overlay(metric_res, coords, cv2.imread(refim, cv2.IMREAD_GRAYSCALE),
                                                                     metric, label, indiv_summary)

                            if indiv_summary.get(DisplayParams.ORG_VIDEO):
                                ax_params = indiv_summary.get(DisplayParams.AXES, dict())


                                starting = ax_params.get(DisplayParams.CMIN, np.nanpercentile(stim_iORG_summary[q].flatten(), 1))
                                stopping = ax_params.get(DisplayParams.CMAX, np.nanpercentile(stim_iORG_summary[q].flatten(), 99))


                                normmap = mpl.colors.Normalize(vmin=starting, vmax=stopping, clip=True)
                                mapper = plt.cm.ScalarMappable(cmap=plt.get_cmap(ax_params.get(DisplayParams.CMAP, "viridis")),
                                                               norm=normmap)

                                video_profiles = np.zeros((stim_datasets[0].avg_image_data.shape[0],
                                                           stim_datasets[0].avg_image_data.shape[1],
                                                           len(all_frmstmp)))

                                i=0 
                                for coords, viability in all_query_status[mode][folder][q].loc[:, "Viable for single-cell summary?"].items():
                                    if viability:
                                        video_profiles[int(coords[1]), int(coords[0]), :] = stim_iORG_summary[q][i,:]
                                    i+=1


                                video_profiles[np.isnan(video_profiles)] = starting
                                save_video(result_path.joinpath(str(subject_IDs[0]) + "_" + mode +"_pooled_pixelpop_iORG_" + indiv_sum_method + "_" +folder.name +"_"+ start_timestamp +"_"+ query_loc_names[q]+ ".avi"),
                                           video_profiles, pooled_framerate.item(),
                                           scalar_mapper=mapper)

                                del video_profiles

                            stim_iORG_summary[q] = None

                            tryagain = True
                            while tryagain:
                                try:
                                    indiv_iORG_result[q].to_csv(indiv_respath)
                                    tryagain = False
                                except PermissionError:
                                    tryagain = messagebox.askyesno(title="File: " + str(indiv_respath) + " is unable to be written.",
                                        message="The result file may be open. Close the file, then try to write again?")

                            if debug_params.get(DebugParams.PLOT_VALID_QUERY_LOCS):
                                figure_label = "Debug- Included cells from "+ mode + " in query location: "+ query_loc_names[q] + " in " + folder.name
                                plt.figure(figure_label)
                                folder_display_dict["debug_"+mode + "_inc_cells_"+query_loc_names[q] + "_" +folder.name +"_"+ start_timestamp ] = figure_label
                                refim = allData.loc[group_filter & folder_filter & mode_filter & refim_filter, AcquisiPaths.DATA_PATH].values[0]

                                plt.title(figure_label)
                                plt.imshow(cv2.imread(refim, cv2.IMREAD_GRAYSCALE), cmap='gray')
                                viability = all_query_status[mode][folder][q].loc[:, "Viable for single-cell summary?"]

                                viable = []
                                nonviable = []
                                for coords, viability in viability.items():
                                    if viability:
                                        viable.append(coords)
                                    else:
                                        nonviable.append(coords)
                                viable = np.array(viable)
                                nonviable = np.array(nonviable)

                                if viable.size > 0:
                                    plt.scatter(viable[:, 0], viable[:, 1], s=4, c="c", alpha=0.3)
                                if nonviable.size >0:
                                    plt.scatter(nonviable[:, 0], nonviable[:, 1], s=4, c="red", alpha=0.3)
                                 

                        all_query_status[mode][folder][q].sort_index(inplace=True)
                        all_query_status[mode][folder][q].to_csv(result_path.joinpath(str(subject_IDs[0]) +"_"+folder.name +  "_" + mode + "_query_loc_status_" + str(folder.name) +
                                                   "_" + query_loc_names[q] + "_coords_" + start_timestamp + ".csv"))

                    auto_selected_values.to_csv(result_path.joinpath(str(subject_IDs[0]) +"_"+folder.name +  "_" + mode + "_autodetected_params_" + str(folder.name) +"_"+ start_timestamp + ".csv"))

                    respath = result_path.joinpath(str(subject_IDs[0]) +"_"+folder.name +  "_" + mode + "_pop_summary_"+ indiv_sum_method +"_metrics_" + start_timestamp +".csv")
                    tryagain = True
                    while tryagain:
                        try:
                            pop_iORG_result_datframe.to_csv(respath)
                            tryagain = False
                        except PermissionError:
                            tryagain=messagebox.askyesno(title="File: " + str(respath) + " is unable to be saved.",
                                                          message="The result file may be open. Close the file, then try to write again?")

                    if display_params.get(DisplayParams.PAUSE_PER_FOLDER, False):
                        plt.show(block=False)
                        plt.waitforbuttonpress()

                    # Save the figures to the result folder, if requested.

                    for fname, figname in folder_display_dict.items():
                        plt.figure(figname)
                        sublayout = plt.gca().get_gridspec()
                        if sublayout is not None:
                            plt.gcf().set_size_inches(5*sublayout.ncols, 5*sublayout.nrows)
                        else:
                            plt.gcf().set_size_inches(5, 5)

                        the_lines = plt.gca().get_lines()
                        for l, line in enumerate(the_lines):
                            # Get everything that is associated with each line but ISNT THE LINE ITSELF, and strip its label.
                            for child in plt.gca().findobj(lambda obj: obj.get_label() == line.get_label() and obj is not line):
                                child.set_label(None)

                        handles, labels = plt.gca().get_legend_handles_labels()
                        if labels:
                            plt.legend()

                        plt.draw()
                        for ext in saveas_ext:
                            tryagain = True
                            while tryagain:
                                try:
                                    plt.savefig(result_path.joinpath(fname+"."+ext), dpi=300)
                                    tryagain = False
                                except PermissionError:
                                    tryagain = messagebox.askyesno(
                                        title="Figure " + str(fname+"."+ext) + " is unable to be saved.",
                                        message="The figure file may be open. Close the file, then try to write again?")


                        plt.clf()
                        plt.close(figname)

                    folder_display_dict = {}

                    # Save the json used to analyze this data, for auditing.
                    out_json = Path(config_path).stem + "_ran_at_" + start_timestamp + ".json"
                    out_json = result_path.joinpath(out_json)


                    audit_json_dict = {ConfigFields.VERSION: dat_form.get(ConfigFields.VERSION, "none"),
                                       ConfigFields.DESCRIPTION: dat_form.get(ConfigFields.DESCRIPTION, "none"),
                                       PreAnalysisPipeline.NAME: preanalysis_dat_format,
                                       Analysis.NAME: analysis_dat_format}

                    audit_json_dict["runtime-version"] = ocvl.function.__version__

                    with open(out_json, 'w') as f:
                        json.dump(audit_json_dict, f, indent=2)

                    # Save the log file to the result file.
                    runlog = "analysis_runlog_" + start_timestamp + ".txt"
                    shutil.copyfile("fcell_analysis_log.txt", result_path.joinpath(runlog))

        # # Save the group-comparison figures to the result folder, if requested.
        # plt.show(block=False)

        for fname, figname in group_display_dict.items():
            plt.figure(figname)
            sublayout = plt.gca().get_gridspec()
            if sublayout is not None:
                plt.gcf().set_size_inches(5 * sublayout.ncols, 5 * sublayout.nrows)
            else:
                plt.gcf().set_size_inches(5, 5)

            the_lines = plt.gca().get_lines()
            for l, line in enumerate(the_lines):
                # Get everything that is associated with each line but ISNT THE LINE ITSELF, and strip its label.
                for child in plt.gca().findobj(lambda obj: obj.get_label() == line.get_label() and obj is not line):
                    child.set_label(None)

            plt.legend()
            plt.draw()

            for ext in saveas_ext:
                tryagain = True
                while tryagain:
                    try:
                        plt.savefig(result_path.joinpath(fname + "." + ext), dpi=300)
                        tryagain = False
                    except PermissionError:
                        tryagain = messagebox.askyesno(
                            title="Figure " + str(fname + "." + ext) + " is unable to be saved.",
                            message="The figure file may be open. Close the file, then try to write again?")
            plt.clf()
            plt.close(figname)

    logging.debug("Say WHAT")

    plt.close('all')
    gc.collect()

    return allData

if __name__ == "__main__":
    mp.freeze_support()

    pName = None
    json_fName = Path()

    colorama.init()

    # Set up our logger.
    logger = logging.getLogger("ORG_Logger")
    logger.propagate = False

    streamlogger = logging.StreamHandler()
    streamlogger.setLevel(logging.DEBUG)
    streamlogger.setFormatter(LogFormatter())

    filelogger = logging.FileHandler("fcell_analysis_log.txt", mode="w")
    filelogger.setLevel(logging.DEBUG)
    filelogger.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)"))

    logger.addHandler(streamlogger)
    logger.addHandler(filelogger)
    logger.setLevel(logging.DEBUG)

    print(Style.BRIGHT + Fore.LIGHTBLUE_EX + "\u222B-Cell Analysis")
    logger.info( "Package Version: " + ocvl.function.__version__)

    pName = filedialog.askdirectory(title="Select the folder containing all videos of interest.", initialdir=pName)
    if not pName:
        sys.exit(1)

    # We should be 3 levels up from here. Kinda jank, will need to change eventually
    conf_path = Path(os.path.dirname(__file__)).parent.parent.joinpath("config_files")

    json_fName = filedialog.askopenfilename(title="Select the configuration json file.", initialdir=conf_path,
                                            filetypes=[("JSON Configuration Files", "*.json")])
    if not json_fName:
        sys.exit(2)

    allData_db = iORG_summary_and_analysis(pName, Path(json_fName))

    while allData_db is None or allData_db.empty or allData_db[allData_db[DataFormat.FORMAT_TYPE] == DataFormat.VIDEO].empty:
        if allData_db[allData_db[DataFormat.FORMAT_TYPE] == DataFormat.VIDEO].empty:
            tryagain = messagebox.askretrycancel("No videos detected.",
                                                 "No video data detected in folder using patterns detected in json. \nSelect new config/folders (retry) or exit? (cancel)")
            if not tryagain:
                sys.exit(3)

        if allData_db.empty:
            tryagain = messagebox.askretrycancel("No data detected.",
                                                 "No data detected in folder using patterns detected in json. \nSelect new config/folders (retry) or exit? (cancel)")
            if tryagain:
                sys.exit(3)

        pName = filedialog.askdirectory(title="Select the folder containing all videos of interest.", initialdir=pName)
        if not pName:
            sys.exit(1)

        # We should be 3 levels up from here. Kinda jank, will need to change eventually
        conf_path = Path(os.path.dirname(__file__)).parent.parent.joinpath("config_files")

        json_fName = filedialog.askopenfilename(title="Select the configuration json file.", initialdir=conf_path,
                                                filetypes=[("JSON Configuration Files", "*.json")])
        if not json_fName:
            sys.exit(2)

        allData_db = iORG_summary_and_analysis(pName, Path(json_fName))

    input(Style.BRIGHT + Fore.LIGHTBLUE_EX + "Press any key to exit...")
