# -*- coding: utf-8 -*-
"""Utility functions for session date and type management.

This module provides shared functionality for mapping session dates to
experimental conditions (train/test/validation/online) across different
ECoG tasks (SyllableRepetition, KeywordReading, etc.).

Author: kag
Created: 2025-01-09
"""

import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd


def setup_channel_mappings(
    csv_file_path: Optional[str], channel_names: List[str], bad_channels: List[str]
) -> Tuple[
    List[str],
    dict,
    List[int],
    dict,
    List[int],
    List[int],
    Optional[Tuple[int, str, int]],
]:
    """Setup channel mappings for ECoG visualization.

    Args:
        csv_file_path: Path to CSV file containing signal data
        channel_names: List of channel names as fallback
        bad_channels: List of bad channel names

    Returns:
        tuple: (signal_columns, dorsal_channel_map, dorsal_channel_ids,
               ventral_channel_map, ventral_channel_ids, bad_channel_ids, ainp1_channel)
    """
    # Get CSV column order for proper signal indexing
    if csv_file_path and Path(csv_file_path).exists():
        csv_df = pd.read_csv(csv_file_path)
        signal_columns = [col for col in csv_df.columns if col not in ["sample_index"]]
    else:
        # Fallback to channel names order
        signal_columns = channel_names

    # Channel mapping - use CSV column order, not database order
    ecog_channels = []
    for ch_name in signal_columns:
        if ch_name.startswith("chan"):
            csv_col_index = signal_columns.index(ch_name)
            match = re.search(r"\d+", ch_name)
            if match:
                channel_id = int(match.group())
                ecog_channels.append((csv_col_index, ch_name, channel_id))

    # Separate dorsal and ventral
    dorsal_channels = [
        (i, name, ch_id) for i, name, ch_id in ecog_channels if 65 <= ch_id <= 128
    ]
    ventral_channels = [
        (i, name, ch_id) for i, name, ch_id in ecog_channels if 1 <= ch_id <= 64
    ]

    # Get bad channel IDs
    bad_channel_ids = []
    for bad_ch in bad_channels:
        match = re.search(r"\d+", bad_ch)
        if match:
            bad_channel_ids.append(int(match.group()))

    # Create channel mappings
    def create_channel_mapping(channels, channel_range):
        """Create mapping from channel_id to signal column index."""
        channel_map = {ch_id: i for i, name, ch_id in channels}
        full_channel_ids = list(channel_range)
        return channel_map, full_channel_ids

    # Get channel mappings
    dorsal_channel_map, dorsal_channel_ids = create_channel_mapping(
        dorsal_channels, range(65, 129)
    )
    ventral_channel_map, ventral_channel_ids = create_channel_mapping(
        ventral_channels, range(1, 65)
    )

    # Find ainp1 channel
    ainp1_channel = None
    if "ainp1" in signal_columns:
        csv_col_index = signal_columns.index("ainp1")
        ainp1_channel = (csv_col_index, "ainp1", 1)

    return (
        signal_columns,
        dorsal_channel_map,
        dorsal_channel_ids,
        ventral_channel_map,
        ventral_channel_ids,
        bad_channel_ids,
        ainp1_channel,
    )


def get_session_type(session_date: str) -> str:
    """Map session date to experimental condition type.

    Args:
        session_date: Session date in YYYY_MM_DD format

    Returns:
        Session type: "train", "test", "validation", "online_1", "online_2", "online_3", or "unknown"

    Mapping Rules:
        - 2022_11_04: "validation"
        - 2022_11_03: "test"
        - Specific training dates: "train"
          (2022_09_22, 2022_09_23, 2022_09_28, 2022_09_30,
           2022_10_05, 2022_10_06, 2022_10_10, 2022_10_27)
        - Specific online dates (chronological): 
          * 2023_04_14: "online_1"
          * 2023_04_18: "online_2" 
          * 2023_04_21: "online_3"
        - Other dates > 2022_11_04: "online"
        - All others: "unknown"
    """
    # Define training session dates
    train_dates = {
        "2022_09_22",
        "2022_09_23",
        "2022_09_28",
        "2022_09_30",
        "2022_10_05",
        "2022_10_06",
        "2022_10_10",
        "2022_10_27",
    }

    # Validation date
    validation_date = "2022_11_04"

    # Test date
    test_date = "2022_11_03"
    
    # Specific online session dates (chronological)
    online_dates = {
        "2023_04_14": "online_1",
        "2023_04_18": "online_2", 
        "2023_04_21": "online_3",
    }

    # Check specific mappings first
    if session_date in train_dates:
        return "train"
    elif session_date == test_date:
        return "test"
    elif session_date == validation_date:
        return "validation"
    elif session_date in online_dates:
        return online_dates[session_date]
    else:
        # Check if date is after validation date (generic online sessions)
        try:
            session_dt = datetime.strptime(session_date, "%Y_%m_%d")
            validation_dt = datetime.strptime(validation_date, "%Y_%m_%d")

            if session_dt > validation_dt:
                return "online"
            else:
                return "unknown"

        except ValueError:
            # Invalid date format
            return "unknown"


def validate_session_date(session_date: str) -> bool:
    """Validate that session date follows YYYY_MM_DD format.

    Args:
        session_date: Session date string to validate

    Returns:
        True if valid format, False otherwise
    """
    try:
        datetime.strptime(session_date, "%Y_%m_%d")
        return True
    except ValueError:
        return False


def get_all_train_dates() -> set:
    """Get all training session dates.

    Returns:
        Set of training session date strings
    """
    return {
        "2022_09_22",
        "2022_09_23",
        "2022_09_28",
        "2022_09_30",
        "2022_10_05",
        "2022_10_06",
        "2022_10_10",
        "2022_10_27",
    }


def get_session_info(session_date: str) -> dict:
    """Get comprehensive session information.

    Args:
        session_date: Session date in YYYY_MM_DD format

    Returns:
        Dictionary with session metadata including type, chronological order, etc.
    """
    session_type = get_session_type(session_date)
    is_valid_date = validate_session_date(session_date)

    info = {
        "session_date": session_date,
        "session_type": session_type,
        "is_valid_date": is_valid_date,
        "is_train": session_type == "train",
        "is_test": session_type == "test",
        "is_validation": session_type == "validation",
        "is_online": session_type.startswith("online"),  # Matches "online", "online_1", "online_2", "online_3"
    }

    # Add chronological order if valid date
    if is_valid_date:
        try:
            session_dt = datetime.strptime(session_date, "%Y_%m_%d")
            info["datetime"] = session_dt
            info["year"] = session_dt.year
            info["month"] = session_dt.month
            info["day"] = session_dt.day
            info["day_of_year"] = session_dt.timetuple().tm_yday
        except ValueError:
            pass

    return info


# For backward compatibility - create the mapping dictionary
def create_session_type_mapping() -> dict:
    """Create session type mapping dictionary for backward compatibility.

    Returns:
        Dictionary mapping session dates to types
    """
    mapping = {}

    # Add all training dates
    for date in get_all_train_dates():
        mapping[date] = "train"

    # Add other specific dates
    mapping["2022_11_03"] = "test"
    mapping["2022_11_04"] = "validation"

    # Note: Online dates are determined dynamically based on date comparison
    # so they're not included in this static mapping

    return mapping
