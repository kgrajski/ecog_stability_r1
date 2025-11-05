# -*- coding: utf-8 -*-
"""
Unified database schema for ECoG task data.

This module provides a single source of truth for database schemas across
all ECoG tasks (KRT, SRT, future tasks) with consistent table structures
and field naming conventions.

Author: kag
Created: 2025-01-21
"""

import sqlite3
from typing import Dict, Any


def get_unified_schema() -> Dict[str, str]:
    """Get unified database schema SQL statements.
    
    Returns:
        Dictionary with table names as keys and CREATE TABLE statements as values
    """
    return {
        'sessions': """
            CREATE TABLE IF NOT EXISTS sessions (
                session_date TEXT,
                session_type TEXT NOT NULL,
                block_id TEXT DEFAULT '01', 
                task TEXT NOT NULL,
                mat_file_path TEXT,
                csv_file_path TEXT,
                n_trials INTEGER,
                n_channels INTEGER,
                n_time_samples INTEGER,
                sampling_rate INTEGER,
                duration_seconds REAL,
                n_bad_channels INTEGER,
                bad_channels TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (session_date, block_id, task)
            )
        """,
        
        'channels': """
            CREATE TABLE IF NOT EXISTS channels (
                session_date TEXT,
                block_id TEXT,
                task TEXT,
                channel_id INTEGER,
                channel_name TEXT,
                channel_gain REAL,
                channel_offset REAL,
                is_bad_channel BOOLEAN,
                PRIMARY KEY (session_date, block_id, task, channel_id),
                FOREIGN KEY (session_date, block_id, task) REFERENCES sessions (session_date, block_id, task)
            )
        """,
        
        'trials': """
            CREATE TABLE IF NOT EXISTS trials (
                session_date TEXT,
                block_id TEXT,
                task TEXT,
                trial_id INTEGER,
                stimulus_code INTEGER,
                stimulus_name TEXT,
                repetition_index INTEGER,
                stimulus_onset_sample INTEGER,
                stimulus_offset_sample INTEGER,
                stimulus_onset_time_seconds REAL,
                stimulus_offset_time_seconds REAL,
                stimulus_duration_seconds REAL,
                session_type TEXT,
                PRIMARY KEY (session_date, block_id, task, trial_id),
                FOREIGN KEY (session_date, block_id, task) REFERENCES sessions (session_date, block_id, task)
            )
        """,
        
        'stimuli': """
            CREATE TABLE IF NOT EXISTS stimuli (
                task TEXT,
                stimulus_code INTEGER,
                stimulus_name TEXT,
                audio_path TEXT,  -- NULL for tasks without audio files (e.g., KRT)
                PRIMARY KEY (task, stimulus_code)
            )
        """
    }


def create_unified_database(db_path: str) -> None:
    """Create database with unified schema.
    
    Args:
        db_path: Path to SQLite database file
    """
    schema = get_unified_schema()
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create all tables
    for table_name, create_statement in schema.items():
        cursor.execute(create_statement)
    
    conn.commit()
    conn.close()
    print(f"Database created with unified schema: {db_path}")


def save_session_data(session_data: Dict[str, Any], db_path: str) -> None:
    """Save session data using unified schema.
    
    Args:
        session_data: Dictionary containing session metadata and data
        db_path: Path to SQLite database file
    """
    # Ensure database exists with correct schema
    create_unified_database(db_path)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Insert session data
    cursor.execute("""
        INSERT OR REPLACE INTO sessions (
            session_date, session_type, block_id, task, mat_file_path, csv_file_path,
            n_trials, n_channels, n_time_samples, sampling_rate, duration_seconds,
            n_bad_channels, bad_channels
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session_data['session_date'],
        session_data['session_type'], 
        session_data['block_id'],
        session_data['task'],
        session_data['mat_file_path'],
        session_data.get('csv_file_path'),
        session_data['n_trials'],
        session_data['n_channels'],
        session_data['n_time_samples'],
        session_data['sampling_rate'],
        session_data['duration_seconds'],
        session_data['n_bad_channels'],
        session_data.get('bad_channels', '')
    ))
    
    # Insert channel data if provided
    if 'channels' in session_data:
        for channel in session_data['channels']:
            cursor.execute("""
                INSERT OR REPLACE INTO channels (
                    session_date, block_id, task, channel_id, channel_name,
                    channel_gain, channel_offset, is_bad_channel
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_data['session_date'],
                session_data['block_id'],
                session_data['task'],
                channel['channel_id'],
                channel['channel_name'],
                channel['channel_gain'],
                channel['channel_offset'],
                channel['is_bad_channel']
            ))
    
    # Insert trial data if provided
    if 'trials' in session_data:
        for trial in session_data['trials']:
            cursor.execute("""
                INSERT OR REPLACE INTO trials (
                    session_date, block_id, task, trial_id, stimulus_code, stimulus_name,
                    repetition_index, stimulus_onset_sample, stimulus_offset_sample, 
                    stimulus_onset_time_seconds, stimulus_offset_time_seconds,
                    stimulus_duration_seconds, session_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_data['session_date'],
                session_data['block_id'],
                session_data['task'],
                trial['trial_id'],
                trial['stimulus_code'],
                trial['stimulus_name'],
                trial['repetition_index'],
                trial['stimulus_onset_sample'],
                trial['stimulus_offset_sample'],
                trial['stimulus_onset_time_seconds'],
                trial['stimulus_offset_time_seconds'],
                trial['stimulus_duration_seconds'],
                session_data['session_type']
            ))
    
    # Insert stimuli data if provided
    if 'stimuli' in session_data:
        for stimulus in session_data['stimuli']:
            cursor.execute("""
                INSERT OR REPLACE INTO stimuli (
                    task, stimulus_code, stimulus_name, audio_path
                ) VALUES (?, ?, ?, ?)
            """, (
                session_data['task'],
                stimulus['stimulus_code'],
                stimulus['stimulus_name'],
                stimulus.get('audio_path')
            ))
    
    conn.commit()
    conn.close()


def load_session_data(session_date: str, block_id: str, task: str, db_path: str) -> Dict[str, Any]:
    """Load session data using unified schema.
    
    Args:
        session_date: Session date in YYYY_MM_DD format
        block_id: Block identifier (e.g., "01", "02")
        task: Task identifier (e.g., "SRT", "KRT")
        db_path: Path to SQLite database file
        
    Returns:
        Dictionary containing session data
        
    Raises:
        ValueError: If session not found in database
    """
    conn = sqlite3.connect(db_path)
    
    # Load session metadata
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM sessions 
        WHERE session_date = ? AND block_id = ? AND task = ?
    """, (session_date, block_id, task))
    
    session_row = cursor.fetchone()
    if not session_row:
        conn.close()
        raise ValueError(f"Session not found: {session_date}, block {block_id}, task {task}")
    
    # Get column names for sessions table
    session_columns = [desc[0] for desc in cursor.description]
    session_data = dict(zip(session_columns, session_row))
    
    # Load channels
    cursor.execute("""
        SELECT * FROM channels 
        WHERE session_date = ? AND block_id = ? AND task = ?
        ORDER BY channel_id
    """, (session_date, block_id, task))
    
    channels_data = cursor.fetchall()
    if channels_data:
        channel_columns = [desc[0] for desc in cursor.description]
        session_data['channels'] = [dict(zip(channel_columns, row)) for row in channels_data]
    
    # Load trials
    cursor.execute("""
        SELECT * FROM trials 
        WHERE session_date = ? AND block_id = ? AND task = ?
        ORDER BY trial_id
    """, (session_date, block_id, task))
    
    trials_data = cursor.fetchall()
    if trials_data:
        trial_columns = [desc[0] for desc in cursor.description]
        session_data['trials'] = [dict(zip(trial_columns, row)) for row in trials_data]
    
    # Load stimuli for this task
    cursor.execute("""
        SELECT * FROM stimuli 
        WHERE task = ?
        ORDER BY stimulus_code
    """, (task,))
    
    stimuli_data = cursor.fetchall()
    if stimuli_data:
        stimuli_columns = [desc[0] for desc in cursor.description]
        session_data['stimuli'] = [dict(zip(stimuli_columns, row)) for row in stimuli_data]
    
    conn.close()
    return session_data
