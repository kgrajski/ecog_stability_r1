#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate LGLP Visualization Inspector HTML

Scans LGLP visualization directory and creates a self-contained HTML inspector
for browsing envelope, correlation matrix, and spatial matrix visualizations.

Author: kag
Created: 2025-11-10
"""

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.paths import get_project_root  # noqa: E402


def parse_visualization_filename(filename):
    """
    Parse visualization filename to extract metadata.
    
    Expected format:
    YYYY_MM_DD_TASK_STIMULUS_repN_blockNN_trialN_FEATURE_TYPE_PREPROCESSING_visualization.html
    
    Example:
    2022_09_22_SRT_BAH_rep0_block01_trial3_envelope_low_gamma_visualization.html
    2022_09_22_SRT_BAH_rep0_block01_trial3_correlation_matrix_low_gamma_visualization.html
    2022_09_22_SRT_BAH_rep0_block01_trial3_correlation_matrix_spatial_low_gamma_visualization.html
    
    Returns:
        dict with metadata or None if parsing fails
    """
    # Remove .html extension
    name = filename.replace('.html', '').replace('.gz', '')
    
    # Split by underscore
    parts = name.split('_')
    
    if len(parts) < 10:
        print(f"Warning: Unexpected filename format: {filename}")
        return None
    
    # Extract date (YYYY_MM_DD)
    date = f"{parts[0]}_{parts[1]}_{parts[2]}"
    
    # Extract task
    task = parts[3]
    
    # Extract stimulus
    stimulus = parts[4]
    
    # Extract repetition (repN)
    rep = parts[5]
    
    # Extract block (blockNN)
    block = parts[6]
    
    # Extract trial (trialN)
    trial = parts[7]
    
    # Determine visualization type and preprocessing
    # Look for known patterns
    remaining = '_'.join(parts[8:])
    
    # Determine viz type
    if 'correlation_matrix_spatial' in remaining:
        viz_type = 'spatial_matrix'
        feature_type = 'correlation_matrix_spatial'
    elif 'partial_correlation_matrix_spatial' in remaining:
        viz_type = 'spatial_matrix'
        feature_type = 'partial_correlation_matrix_spatial'
    elif 'correlation_matrix' in remaining:
        viz_type = 'matrix'
        feature_type = 'correlation_matrix'
    elif 'partial_correlation_matrix' in remaining:
        viz_type = 'matrix'
        feature_type = 'partial_correlation_matrix'
    elif 'envelope' in remaining:
        viz_type = 'envelope'
        feature_type = 'envelope'
    else:
        viz_type = 'unknown'
        feature_type = 'unknown'
    
    # Preprocessing is typically the last part before 'visualization'
    if 'low_gamma' in remaining:
        preprocessing = 'low_gamma'
    elif 'high_gamma' in remaining:
        preprocessing = 'high_gamma'
    else:
        preprocessing = 'unknown'
    
    return {
        'filename': filename,
        'date': date,
        'task': task,
        'stimulus': stimulus,
        'repetition': rep,
        'block': block,
        'trial': trial,
        'viz_type': viz_type,
        'feature_type': feature_type,
        'preprocessing': preprocessing
    }


def scan_visualization_directory(viz_dir):
    """
    Scan visualization directory and collect file metadata.
    Handles both .html and .html.gz files, decompressing .gz files for browser viewing.
    
    Args:
        viz_dir: Path to visualization directory
        
    Returns:
        List of file metadata dictionaries
    """
    import gzip
    import shutil
    
    files = []
    
    if not os.path.exists(viz_dir):
        print(f"Warning: Visualization directory does not exist: {viz_dir}")
        return files
    
    # Find all .html and .html.gz files
    all_files = sorted(os.listdir(viz_dir))
    html_files = [f for f in all_files if f.endswith('.html') or f.endswith('.html.gz')]
    
    print(f"Found {len(html_files)} visualization files")
    
    decompressed_count = 0
    for filename in html_files:
        # If it's a .gz file, decompress it
        if filename.endswith('.html.gz'):
            gz_path = os.path.join(viz_dir, filename)
            html_filename = filename[:-3]  # Remove .gz extension
            html_path = os.path.join(viz_dir, html_filename)
            
            # Decompress if uncompressed version doesn't exist
            if not os.path.exists(html_path):
                try:
                    with gzip.open(gz_path, 'rb') as f_in:
                        with open(html_path, 'wb') as f_out:
                            shutil.copyfileobj(f_in, f_out)
                    decompressed_count += 1
                except Exception as e:
                    print(f"Warning: Failed to decompress {filename}: {e}")
                    continue
            
            # Use the decompressed filename
            filename = html_filename
        
        metadata = parse_visualization_filename(filename)
        if metadata:
            files.append(metadata)
    
    if decompressed_count > 0:
        print(f"Decompressed {decompressed_count} .gz files for browser viewing")
    print(f"Successfully parsed {len(files)} files")
    
    return files


def generate_html_inspector(file_metadata, output_path, viz_dir_rel):
    """
    Generate self-contained HTML inspector.
    
    Args:
        file_metadata: List of file metadata dictionaries
        output_path: Path where HTML file will be written
        viz_dir_rel: Relative path from output_path to visualization directory
    """
    
    # Convert file list to JavaScript array
    files_js = []
    for meta in file_metadata:
        files_js.append(f'"{viz_dir_rel}/{meta["filename"]}"')
    files_array = f"[{', '.join(files_js)}]"
    
    # Convert metadata to JavaScript array
    metadata_js = json.dumps(file_metadata, indent=8)
    
    # Get current timestamp
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # HTML template
    html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LGLP Visualization Inspector</title>
    <style>
        body {{
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #1e1e1e;
            color: #fff;
            overflow: hidden;
        }}

        .header {{
            background: #2d2d30;
            padding: 10px 20px;
            border-bottom: 1px solid #3e3e42;
            display: flex;
            align-items: center;
            justify-content: space-between;
            height: 60px;
            box-sizing: border-box;
        }}

        .title {{
            font-size: 18px;
            font-weight: 600;
            color: #4ec9b0;
        }}

        .controls {{
            display: flex;
            align-items: center;
            gap: 15px;
        }}

        .btn {{
            background: #0e639c;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            cursor: pointer;
            font-size: 14px;
            transition: background 0.2s;
        }}

        .btn:hover {{
            background: #1177bb;
        }}

        .btn:disabled {{
            background: #404040;
            cursor: not-allowed;
            opacity: 0.5;
        }}

        input[type="text"], input[type="number"], select {{
            background: #3c3c3c;
            border: 1px solid #555;
            color: #fff;
            padding: 6px 10px;
            border-radius: 4px;
            font-size: 14px;
        }}

        input[type="text"]:focus, input[type="number"]:focus, select:focus {{
            outline: none;
            border-color: #0e639c;
        }}

        .file-info {{
            background: #252526;
            padding: 8px 20px;
            border-bottom: 1px solid #3e3e42;
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 13px;
        }}

        .file-counter {{
            color: #858585;
        }}

        .current-file {{
            color: #4ec9b0;
            font-weight: 500;
        }}

        .viz-container {{
            position: relative;
            height: calc(100vh - 130px);
            overflow: hidden;
        }}

        .visualization-frame {{
            width: 100%;
            height: 100%;
            border: none;
            display: none;
        }}

        .loading {{
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            color: #858585;
            font-size: 16px;
        }}

        .shortcuts {{
            position: fixed;
            bottom: 20px;
            right: 20px;
            background: #2d2d30;
            border: 1px solid #3e3e42;
            border-radius: 6px;
            padding: 15px;
            font-size: 12px;
            color: #858585;
            opacity: 0.7;
            transition: opacity 0.2s;
        }}

        .shortcuts:hover {{
            opacity: 1;
        }}

        .shortcuts h4 {{
            margin: 0 0 10px 0;
            color: #fff;
            font-size: 13px;
        }}

        .shortcut {{
            display: flex;
            justify-content: space-between;
            gap: 20px;
            margin: 5px 0;
        }}

        .shortcut span:first-child {{
            color: #4ec9b0;
            font-family: 'Courier New', monospace;
        }}

        label {{
            color: #858585;
            font-size: 13px;
            margin-right: 5px;
        }}

        .filter-group {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        select {{
            min-width: 150px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <div class="title">🧠 LGLP Visualization Inspector</div>
        <div class="controls">
            <div class="filter-group">
                <label for="vizTypeFilter">Type:</label>
                <select id="vizTypeFilter" onchange="applyVizTypeFilter()">
                    <option value="all">All Types</option>
                    <option value="envelope">Envelope</option>
                    <option value="matrix">Correlation Matrix</option>
                    <option value="spatial_matrix">Spatial Matrix</option>
                </select>
            </div>
            <div class="filter-group">
                <input type="text" id="searchInput" placeholder="Search..." style="width: 200px;">
                <button class="btn" onclick="searchFiles()">Search</button>
            </div>
            <div class="filter-group">
                <label for="jumpInput">Jump to:</label>
                <input type="number" id="jumpInput" min="1" style="width: 70px;">
                <button class="btn" onclick="jumpToFile()">Go</button>
            </div>
            <button class="btn" id="prevBtn" onclick="previousFile()">← Previous</button>
            <button class="btn" id="nextBtn" onclick="nextFile()">Next →</button>
        </div>
    </div>

    <div class="file-info">
        <div class="current-file" id="fileInfo">Loading...</div>
        <div class="file-counter">
            <span id="currentIndex">1</span> / <span id="totalFiles">0</span>
        </div>
    </div>

    <div class="viz-container">
        <iframe class="visualization-frame" id="vizFrame" src=""></iframe>
        <div class="loading" id="loading">Loading visualization...</div>
    </div>

    <div class="shortcuts">
        <h4>Keyboard Shortcuts</h4>
        <div class="shortcut"><span>→ / Space</span><span>Next</span></div>
        <div class="shortcut"><span>← / Backspace</span><span>Previous</span></div>
        <div class="shortcut"><span>Home</span><span>First file</span></div>
        <div class="shortcut"><span>End</span><span>Last file</span></div>
        <div class="shortcut"><span>Ctrl+F</span><span>Search</span></div>
        <div class="shortcut"><span>Ctrl+G</span><span>Go to file</span></div>
    </div>

    <script>
        // File data (generated: {timestamp})
        const files = {files_array};
        const fileInfo = {metadata_js};

        let currentIndex = 0;
        let searchResults = [];
        let isSearchActive = false;
        let filteredResults = [];
        let isFilterActive = false;

        // DOM elements
        const vizFrame = document.getElementById('vizFrame');
        const loading = document.getElementById('loading');
        const currentIndexEl = document.getElementById('currentIndex');
        const fileInfoEl = document.getElementById('fileInfo');
        const prevBtn = document.getElementById('prevBtn');
        const nextBtn = document.getElementById('nextBtn');
        const jumpInput = document.getElementById('jumpInput');
        const searchInput = document.getElementById('searchInput');
        const vizTypeFilter = document.getElementById('vizTypeFilter');

        function updateDisplay() {{
            const info = fileInfo[currentIndex];
            
            // Determine current active list and index
            let activeList = getActiveList();
            let displayIndex = activeList.findIndex(i => i === currentIndex) + 1;

            currentIndexEl.textContent = displayIndex;
            document.getElementById('totalFiles').textContent = activeList.length;

            // Build display string with visualization type
            const vizTypeLabel = info.viz_type === 'envelope' ? 'Envelope' :
                                info.viz_type === 'matrix' ? 'Corr Matrix' :
                                info.viz_type === 'spatial_matrix' ? 'Spatial Matrix' :
                                info.viz_type;
            
            const infoText = `${{info.date}} | ${{info.task}} | ${{info.stimulus}} | ${{info.repetition}} | ${{info.trial}} | ${{vizTypeLabel}}`;
            fileInfoEl.textContent = infoText;
            
            // Update jump input max value
            jumpInput.max = activeList.length;

            // Update buttons
            const currentActiveIndex = activeList.findIndex(i => i === currentIndex);
            prevBtn.disabled = currentActiveIndex === 0;
            nextBtn.disabled = currentActiveIndex === activeList.length - 1;

            // Load visualization
            loading.style.display = 'block';
            vizFrame.style.display = 'none';
            vizFrame.src = files[currentIndex];
        }}

        function getActiveList() {{
            if (isSearchActive && isFilterActive) {{
                return searchResults.filter(i => filteredResults.includes(i));
            }} else if (isSearchActive) {{
                return searchResults;
            }} else if (isFilterActive) {{
                return filteredResults;
            }} else {{
                return Array.from({{length: files.length}}, (_, i) => i);
            }}
        }}

        function nextFile() {{
            const activeList = getActiveList();
            const activeIndex = activeList.findIndex(i => i === currentIndex);
            if (activeIndex < activeList.length - 1) {{
                currentIndex = activeList[activeIndex + 1];
                updateDisplay();
            }}
        }}

        function previousFile() {{
            const activeList = getActiveList();
            const activeIndex = activeList.findIndex(i => i === currentIndex);
            if (activeIndex > 0) {{
                currentIndex = activeList[activeIndex - 1];
                updateDisplay();
            }}
        }}

        function jumpToFile() {{
            const target = parseInt(jumpInput.value);
            const activeList = getActiveList();
            if (target >= 1 && target <= activeList.length) {{
                currentIndex = activeList[target - 1];
                updateDisplay();
                jumpInput.value = '';
            }}
        }}

        function searchFiles() {{
            const query = searchInput.value.trim().toUpperCase();
            if (!query) {{
                // Clear search
                isSearchActive = false;
                searchResults = [];
                updateDisplay();
                return;
            }}

            searchResults = [];
            for (let i = 0; i < files.length; i++) {{
                const info = fileInfo[i];
                const searchText = `${{info.filename}} ${{info.date}} ${{info.stimulus}} ${{info.repetition}} ${{info.trial}} ${{info.viz_type}}`.toUpperCase();
                if (searchText.includes(query)) {{
                    searchResults.push(i);
                }}
            }}

            if (searchResults.length > 0) {{
                isSearchActive = true;
                currentIndex = searchResults[0];
                updateDisplay();
                alert(`Found ${{searchResults.length}} matches. Use Next/Previous to navigate through results.`);
            }} else {{
                alert('No matches found.');
            }}
        }}

        function applyVizTypeFilter() {{
            const filterValue = vizTypeFilter.value;
            
            if (filterValue === 'all') {{
                isFilterActive = false;
                filteredResults = [];
            }} else {{
                isFilterActive = true;
                filteredResults = [];
                
                for (let i = 0; i < fileInfo.length; i++) {{
                    if (fileInfo[i].viz_type === filterValue) {{
                        filteredResults.push(i);
                    }}
                }}
            }}
            
            // Reset to first item in filtered/unfiltered list
            const activeList = getActiveList();
            if (activeList.length > 0) {{
                currentIndex = activeList[0];
            }} else {{
                currentIndex = 0;
            }}
            
            updateDisplay();
        }}

        // Keyboard shortcuts
        document.addEventListener('keydown', function(e) {{
            if (e.target.tagName === 'INPUT') return; // Don't interfere with input fields

            switch(e.key) {{
                case 'ArrowRight':
                case ' ':
                    e.preventDefault();
                    nextFile();
                    break;
                case 'ArrowLeft':
                case 'Backspace':
                    e.preventDefault();
                    previousFile();
                    break;
                case 'Home':
                    e.preventDefault();
                    currentIndex = 0;
                    isSearchActive = false;
                    searchResults = [];
                    isFilterActive = false;
                    filteredResults = [];
                    vizTypeFilter.value = 'all';
                    updateDisplay();
                    break;
                case 'End':
                    e.preventDefault();
                    const activeList = getActiveList();
                    if (activeList.length > 0) {{
                        currentIndex = activeList[activeList.length - 1];
                    }}
                    updateDisplay();
                    break;
                case 'f':
                    if (e.ctrlKey || e.metaKey) {{
                        e.preventDefault();
                        searchInput.focus();
                    }}
                    break;
                case 'g':
                    if (e.ctrlKey || e.metaKey) {{
                        e.preventDefault();
                        jumpInput.focus();
                    }}
                    break;
            }}
        }});

        // Handle iframe load
        vizFrame.onload = function() {{
            loading.style.display = 'none';
            vizFrame.style.display = 'block';
        }};

        // Initialize
        updateDisplay();
    </script>
</body>
</html>'''
    
    # Write HTML file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"\n✅ Generated: {output_path}")
    print(f"   Total files: {len(file_metadata)}")
    
    # Count by type
    type_counts = {}
    for meta in file_metadata:
        viz_type = meta['viz_type']
        type_counts[viz_type] = type_counts.get(viz_type, 0) + 1
    
    print(f"   Breakdown:")
    for viz_type, count in sorted(type_counts.items()):
        print(f"     - {viz_type}: {count}")


def main():
    """Main function."""
    print("=" * 80)
    print("LGLP VISUALIZATION INSPECTOR GENERATOR")
    print("=" * 80)
    
    # Get paths
    project_dir = get_project_root()
    viz_dir = os.path.join(project_dir, "data/processed/angrick_lglp/trial_visualizations")
    output_path = os.path.join(project_dir, "scripts/lglp_visualization_inspector.html")
    
    print(f"\nProject directory: {project_dir}")
    print(f"Visualization directory: {viz_dir}")
    print(f"Output file: {output_path}")
    
    # Scan visualization directory
    print(f"\nScanning visualization directory...")
    file_metadata = scan_visualization_directory(viz_dir)
    
    if not file_metadata:
        print("\n❌ No visualization files found! Run 02-kag-visualize-trial-data.py first.")
        return 1
    
    # Determine relative path from output to viz directory
    viz_dir_rel = "../data/processed/angrick_lglp/trial_visualizations"
    
    # Generate HTML inspector
    print(f"\nGenerating HTML inspector...")
    generate_html_inspector(file_metadata, output_path, viz_dir_rel)
    
    print(f"\n{'='*80}")
    print("✅ DONE!")
    print(f"{'='*80}")
    print(f"\nTo use: Open {output_path} in your browser")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

