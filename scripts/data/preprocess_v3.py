#!/usr/bin/env python
"""
EV_GNN Data Preprocessing Pipeline v3

Key Changes from v2:
1. FILTER: ChargePoint filtered to DC Fast only (remove Level 2)
2. AGGREGATE: EVSEs aggregated to physical station locations

Station Definition:
- ChargePoint: Group by "Station Name" (multiple EVSEs per station)
- ZEFNET: Group by "name" + "address"
- EV Connect: Group by "Station Name" + "Address"
- Electric Era: Group by "address" + "city"
- Kempower: Group by "stationName" or "Address"

All times converted to EST (America/New_York).

Usage:
    python scripts/data/preprocess.py
"""

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from tqdm import tqdm
import torch

# =============================================================================
# Configuration
# =============================================================================
PROJECT_ROOT = os.environ.get('EV_GNN_ROOT', '/home/jovyan/GNN')
EXCEL_FILE = f"{PROJECT_ROOT}/data/raw/Session Details.xlsx"
PROCESSED_DIR = f"{PROJECT_ROOT}/data/processed"
GRAPHS_DIR = f"{PROJECT_ROOT}/data/graphs"

# Sheet name mapping
SHEET_NAMES = {
    'ChargePoint': 'ChargePoint',
    'ZEFNET': 'ZEFNET',
    'EVConnect': 'EV Connect',
    'ElectricEra': 'Electric Era',
    'Kempower': 'Kempower',
}

# Minimum sessions to include a station
MIN_SESSIONS = 20

# Target timezone
TARGET_TZ = "America/New_York"  # EST/EDT

# DC Fast filter for ChargePoint
DC_FAST_KEYWORDS = ['DC', 'DCFC', 'Fast', 'CCS', 'CHAdeMO']

print(f"Project root: {PROJECT_ROOT}")
print(f"Excel file: {EXCEL_FILE}")
print(f"Target timezone: {TARGET_TZ} (EST/EDT)")
print(f"\n NEW: Filtering ChargePoint to DC Fast only")
print(f" NEW: Aggregating EVSEs to physical station locations")

# =============================================================================
# Timezone Handling
# =============================================================================

TZ_MAPPING = {
    "EST": "America/New_York", "EDT": "America/New_York",
    "CST": "America/Chicago", "CDT": "America/Chicago",
    "MST": "America/Denver", "MDT": "America/Denver",
    "PST": "America/Los_Angeles", "PDT": "America/Los_Angeles",
    "ET": "America/New_York", "CT": "America/Chicago",
    "MT": "America/Denver", "PT": "America/Los_Angeles",
}

STATE_TZ_MAPPING = {
    'CT': 'America/New_York', 'DE': 'America/New_York', 'FL': 'America/New_York',
    'GA': 'America/New_York', 'IN': 'America/New_York', 'KY': 'America/New_York',
    'ME': 'America/New_York', 'MD': 'America/New_York', 'MA': 'America/New_York',
    'MI': 'America/New_York', 'NH': 'America/New_York', 'NJ': 'America/New_York',
    'NY': 'America/New_York', 'NC': 'America/New_York', 'OH': 'America/New_York',
    'PA': 'America/New_York', 'RI': 'America/New_York', 'SC': 'America/New_York',
    'VT': 'America/New_York', 'VA': 'America/New_York', 'WV': 'America/New_York',
    'DC': 'America/New_York',
    'AL': 'America/Chicago', 'AR': 'America/Chicago', 'IL': 'America/Chicago',
    'IA': 'America/Chicago', 'KS': 'America/Chicago', 'LA': 'America/Chicago',
    'MN': 'America/Chicago', 'MS': 'America/Chicago', 'MO': 'America/Chicago',
    'NE': 'America/Chicago', 'ND': 'America/Chicago', 'OK': 'America/Chicago',
    'SD': 'America/Chicago', 'TN': 'America/Chicago', 'TX': 'America/Chicago',
    'WI': 'America/Chicago',
    'AZ': 'America/Phoenix', 'CO': 'America/Denver', 'MT': 'America/Denver',
    'NM': 'America/Denver', 'UT': 'America/Denver', 'WY': 'America/Denver',
    'ID': 'America/Denver',
    'CA': 'America/Los_Angeles', 'NV': 'America/Los_Angeles',
    'OR': 'America/Los_Angeles', 'WA': 'America/Los_Angeles',
    'AK': 'America/Anchorage', 'HI': 'Pacific/Honolulu',
    'TENNESSEE': 'America/Chicago',
}


def setup_pytz():
    """Ensure pytz is available."""
    try:
        import pytz
        return pytz
    except ImportError:
        print("Installing pytz...")
        import subprocess
        subprocess.check_call(['pip', 'install', '-q', 'pytz'])
        import pytz
        return pytz


# =============================================================================
# Provider-Specific Processing Functions
# =============================================================================

def process_chargepoint(df):
    """
    Process ChargePoint data.
    - Filter to DC Fast only
    - Use "Station Name" as station_id (aggregates multiple EVSEs)
    """
    pytz = setup_pytz()
    target_tz = pytz.timezone(TARGET_TZ)
    
    print("  Format: Naive datetime + timezone column")
    
    # =========================================
    # FILTER TO DC FAST ONLY
    # =========================================
    original_count = len(df)
    
    # Check Port Type column
    if 'Port Type' in df.columns:
        port_types = df['Port Type'].value_counts()
        print(f"    Port Type distribution (before filter):")
        for pt, count in port_types.items():
            print(f"      • {pt}: {count:,}")
        
        # Filter to DC Fast
        dc_mask = df['Port Type'].str.contains('|'.join(DC_FAST_KEYWORDS), case=False, na=False)
        df = df[dc_mask].copy()
        
        print(f"     Filtered to DC Fast: {len(df):,} / {original_count:,} sessions ({100*len(df)/original_count:.1f}%)")
    else:
        print("     No 'Port Type' column found, keeping all data")
    
    if len(df) == 0:
        print("     No DC Fast sessions found!")
        return pd.DataFrame()
    
    # =========================================
    # USE STATION NAME AS STATION ID
    # =========================================
    result = pd.DataFrame()
    
    # Create station_id from Station Name (aggregates multiple EVSEs at same location)
    # Clean station name: remove extra spaces, standardize
    station_names = df['Station Name'].fillna('Unknown').astype(str).str.strip()
    result['station_id'] = 'CP_' + station_names.str.replace(r'[^\w\s-]', '', regex=True).str.replace(r'\s+', '_', regex=True)
    
    # Keep original station name for reference
    result['station_name'] = df['Station Name']
    
    # Store EVSE count per station for reference
    result['evse_id'] = df['EVSE ID'].astype(str)
    
    # Parse and convert times
    start_dt = pd.to_datetime(df['Start Date'], errors='coerce')
    end_dt = pd.to_datetime(df['End Date'], errors='coerce')
    start_tz_col = df.get('Start Time Zone', pd.Series(['EST'] * len(df)))
    end_tz_col = df.get('End Time Zone', pd.Series(['EST'] * len(df)))
    
    # Show timezone distribution
    tz_counts = start_tz_col.value_counts()
    print(f"    Timezone distribution: {tz_counts.to_dict()}")
    
    # Convert to EST
    start_est = []
    end_est = []
    
    for dt, tz_abbr in zip(start_dt, start_tz_col):
        if pd.isna(dt):
            start_est.append(pd.NaT)
            continue
        try:
            tz_name = TZ_MAPPING.get(str(tz_abbr).strip().upper(), 'America/New_York')
            source_tz = pytz.timezone(tz_name)
            dt_aware = source_tz.localize(dt)
            dt_target = dt_aware.astimezone(target_tz)
            start_est.append(dt_target.replace(tzinfo=None))
        except:
            start_est.append(dt)
    
    for dt, tz_abbr in zip(end_dt, end_tz_col):
        if pd.isna(dt):
            end_est.append(pd.NaT)
            continue
        try:
            tz_name = TZ_MAPPING.get(str(tz_abbr).strip().upper(), 'America/New_York')
            source_tz = pytz.timezone(tz_name)
            dt_aware = source_tz.localize(dt)
            dt_target = dt_aware.astimezone(target_tz)
            end_est.append(dt_target.replace(tzinfo=None))
        except:
            end_est.append(dt)
    
    result['start_time'] = pd.Series(start_est)
    result['end_time'] = pd.Series(end_est)
    
    result['energy_kwh'] = pd.to_numeric(df['Energy (kWh)'], errors='coerce')
    result['latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
    result['longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
    result['port_type'] = df['Port Type'].fillna('DC Fast')
    result['city'] = df['City']
    result['state'] = df['State/Province']
    result['provider'] = 'ChargePoint'
    
    valid = result['start_time'].notna().sum()
    print(f"     Converted {valid:,} / {len(df):,} to EST")
    
    # Count unique stations vs EVSEs
    n_evses = result['evse_id'].nunique()
    n_stations = result['station_id'].nunique()
    print(f"     Aggregating {n_evses} EVSEs → {n_stations} physical stations")
    
    return result


def process_zefnet(df):
    """
    Process ZEFNET data.
    - Use "name" as station_id (already station-level)
    """
    pytz = setup_pytz()
    target_tz = pytz.timezone(TARGET_TZ)
    
    print("  Format: ISO 8601 with timezone offset")
    print("  Port Type: All DC Fast ✓")
    
    result = pd.DataFrame()
    
    # Use name as station identifier
    station_names = df['name'].fillna('Unknown').astype(str).str.strip()
    result['station_id'] = 'ZEF_' + station_names.str.replace(r'[^\w\s-]', '', regex=True).str.replace(r'\s+', '_', regex=True)
    result['station_name'] = df['name']
    result['evse_id'] = df['serial'].astype(str)
    
    # Parse ISO format with timezone
    start_dt = pd.to_datetime(df['start'], errors='coerce', utc=False)
    
    # Convert to EST
    start_est = []
    for dt in start_dt:
        if pd.isna(dt):
            start_est.append(pd.NaT)
            continue
        try:
            if dt.tzinfo is not None:
                dt_target = dt.astimezone(target_tz)
                start_est.append(dt_target.replace(tzinfo=None))
            else:
                source_tz = pytz.timezone('America/Chicago')
                dt_aware = source_tz.localize(dt)
                dt_target = dt_aware.astimezone(target_tz)
                start_est.append(dt_target.replace(tzinfo=None))
        except:
            start_est.append(dt.replace(tzinfo=None) if hasattr(dt, 'replace') else pd.NaT)
    
    result['start_time'] = pd.Series(start_est)
    
    # Calculate end time from duration
    try:
        duration_td = pd.to_timedelta(df['duration'], errors='coerce')
        result['end_time'] = result['start_time'] + duration_td
    except:
        result['end_time'] = pd.NaT
    
    result['energy_kwh'] = pd.to_numeric(df['energy'], errors='coerce')
    result['latitude'] = np.nan
    result['longitude'] = np.nan
    result['port_type'] = 'DC Fast'
    result['city'] = df['city']
    result['state'] = df['state']
    result['provider'] = 'ZEFNET'
    
    valid = result['start_time'].notna().sum()
    print(f"     Converted {valid:,} / {len(df):,} to EST")
    
    n_evses = result['evse_id'].nunique()
    n_stations = result['station_id'].nunique()
    print(f"     {n_evses} EVSEs → {n_stations} physical stations")
    
    return result


def process_evconnect(df):
    """
    Process EV Connect data.
    - Use "Station Name" as station_id
    """
    pytz = setup_pytz()
    target_tz = pytz.timezone(TARGET_TZ)
    
    print("  Format: Date + Time (12-hour AM/PM)")
    print("  Port Type: All DC Fast ✓")
    
    result = pd.DataFrame()
    
    # Use Station Name as station identifier
    station_names = df['Station Name'].fillna(df['Charge Box ID']).astype(str).str.strip()
    result['station_id'] = 'EVC_' + station_names.str.replace(r'[^\w\s-]', '', regex=True).str.replace(r'\s+', '_', regex=True)
    result['station_name'] = df['Station Name']
    result['evse_id'] = df['Charge Box ID'].astype(str).str.replace('"', '')
    
    # Get date part
    date_col = pd.to_datetime(df['Date'], errors='coerce')
    
    # Parse times
    start_est = []
    end_est = []
    
    for i, row in df.iterrows():
        date_val = date_col.loc[i] if i in date_col.index else None
        
        if pd.isna(date_val):
            start_est.append(pd.NaT)
            end_est.append(pd.NaT)
            continue
        
        try:
            state = str(row.get('State', 'Tennessee')).strip().upper()
            if len(state) > 2:
                state = state[:2] if state not in STATE_TZ_MAPPING else state
            tz_name = STATE_TZ_MAPPING.get(state, 'America/Chicago')
            source_tz = pytz.timezone(tz_name)
            
            date_str = date_val.strftime('%Y-%m-%d')
            connected_str = str(row.get('Connected Time', ''))
            disconnected_str = str(row.get('Disconnected Time', ''))
            
            try:
                start_dt = pd.to_datetime(f"{date_str} {connected_str}", errors='coerce')
                if pd.notna(start_dt):
                    start_aware = source_tz.localize(start_dt)
                    start_target = start_aware.astimezone(target_tz)
                    start_est.append(start_target.replace(tzinfo=None))
                else:
                    start_est.append(pd.NaT)
            except:
                start_est.append(pd.NaT)
            
            try:
                end_dt = pd.to_datetime(f"{date_str} {disconnected_str}", errors='coerce')
                if pd.notna(end_dt):
                    if pd.notna(start_dt) and end_dt < start_dt:
                        end_dt = end_dt + timedelta(days=1)
                    end_aware = source_tz.localize(end_dt)
                    end_target = end_aware.astimezone(target_tz)
                    end_est.append(end_target.replace(tzinfo=None))
                else:
                    end_est.append(pd.NaT)
            except:
                end_est.append(pd.NaT)
                
        except:
            start_est.append(pd.NaT)
            end_est.append(pd.NaT)
    
    result['start_time'] = pd.Series(start_est)
    result['end_time'] = pd.Series(end_est)
    
    result['energy_kwh'] = pd.to_numeric(df['Energy Provided (kWh)'], errors='coerce')
    result['latitude'] = np.nan
    result['longitude'] = np.nan
    result['port_type'] = 'DC Fast'
    result['city'] = df['City']
    result['state'] = df['State']
    result['provider'] = 'EVConnect'
    
    valid = result['start_time'].notna().sum()
    print(f"     Converted {valid:,} / {len(df):,} to EST")
    
    n_evses = result['evse_id'].nunique()
    n_stations = result['station_id'].nunique()
    print(f"     {n_evses} EVSEs → {n_stations} physical stations")
    
    return result


def process_electricera(df):
    """
    Process Electric Era data.
    - Use "address" + "city" as station_id
    """
    pytz = setup_pytz()
    target_tz = pytz.timezone(TARGET_TZ)
    
    print("  Format: ISO 8601 UTC (Z suffix)")
    print("  Port Type: All DC Fast ✓")
    
    result = pd.DataFrame()
    
    # Create station_id from address + city
    addresses = df['address'].fillna('Unknown').astype(str).str.strip()
    cities = df['city'].fillna('Unknown').astype(str).str.strip()
    station_names = addresses + ', ' + cities
    result['station_id'] = 'EE_' + station_names.str.replace(r'[^\w\s,-]', '', regex=True).str.replace(r'\s+', '_', regex=True)
    result['station_name'] = station_names
    result['evse_id'] = df['chargerId'].astype(str)
    
    # Parse UTC timestamps
    start_dt = pd.to_datetime(df['sessionStart'], errors='coerce', utc=True)
    end_dt = pd.to_datetime(df['sessionEnd'], errors='coerce', utc=True)
    
    # Convert to EST
    start_est = []
    end_est = []
    
    for dt in start_dt:
        if pd.isna(dt):
            start_est.append(pd.NaT)
        else:
            try:
                dt_target = dt.astimezone(target_tz)
                start_est.append(dt_target.replace(tzinfo=None))
            except:
                start_est.append(pd.NaT)
    
    for dt in end_dt:
        if pd.isna(dt):
            end_est.append(pd.NaT)
        else:
            try:
                dt_target = dt.astimezone(target_tz)
                end_est.append(dt_target.replace(tzinfo=None))
            except:
                end_est.append(pd.NaT)
    
    result['start_time'] = pd.Series(start_est)
    result['end_time'] = pd.Series(end_est)
    
    result['energy_kwh'] = pd.to_numeric(df['energyDeliveredKwh'], errors='coerce')
    result['latitude'] = np.nan
    result['longitude'] = np.nan
    result['port_type'] = df.get('portType', pd.Series(['DC Fast'] * len(df)))
    result['city'] = df['city']
    result['state'] = df['state']
    result['provider'] = 'ElectricEra'
    
    valid = result['start_time'].notna().sum()
    print(f"     Converted {valid:,} / {len(df):,} to EST")
    
    n_evses = result['evse_id'].nunique()
    n_stations = result['station_id'].nunique()
    print(f"     {n_evses} EVSEs → {n_stations} physical stations")
    
    return result


def process_kempower(df):
    """
    Process Kempower data.
    - Use "stationName" or "Address" + "city" as station_id
    """
    pytz = setup_pytz()
    target_tz = pytz.timezone(TARGET_TZ)
    
    print("  Format: ISO 8601 UTC (Z suffix)")
    print("  Port Type: All DC Fast ✓")
    
    result = pd.DataFrame()
    
    # Create station_id from stationName or Address + city
    if 'stationName' in df.columns and df['stationName'].notna().any():
        station_names = df['stationName'].fillna(df['Address'] + ', ' + df['city']).astype(str).str.strip()
    else:
        addresses = df['Address'].fillna('Unknown').astype(str).str.strip()
        cities = df['city'].fillna('Unknown').astype(str).str.strip()
        station_names = addresses + ', ' + cities
    
    result['station_id'] = 'KP_' + station_names.str.replace(r'[^\w\s,-]', '', regex=True).str.replace(r'\s+', '_', regex=True)
    result['station_name'] = station_names
    result['evse_id'] = df['evseId'].astype(str)
    
    # Parse UTC timestamps
    start_dt = pd.to_datetime(df['startTime'], errors='coerce', utc=True)
    end_dt = pd.to_datetime(df['endTime'], errors='coerce', utc=True)
    
    # Convert to EST
    start_est = []
    end_est = []
    
    for dt in start_dt:
        if pd.isna(dt):
            start_est.append(pd.NaT)
        else:
            try:
                dt_target = dt.astimezone(target_tz)
                start_est.append(dt_target.replace(tzinfo=None))
            except:
                start_est.append(pd.NaT)
    
    for dt in end_dt:
        if pd.isna(dt):
            end_est.append(pd.NaT)
        else:
            try:
                dt_target = dt.astimezone(target_tz)
                end_est.append(dt_target.replace(tzinfo=None))
            except:
                end_est.append(pd.NaT)
    
    result['start_time'] = pd.Series(start_est)
    result['end_time'] = pd.Series(end_est)
    
    result['energy_kwh'] = pd.to_numeric(df['chargedEnergy kwh'], errors='coerce')
    result['latitude'] = np.nan
    result['longitude'] = np.nan
    result['port_type'] = df.get('evseType', pd.Series(['DC Fast'] * len(df)))
    result['city'] = df['city']
    result['state'] = df['state']
    result['provider'] = 'Kempower'
    
    valid = result['start_time'].notna().sum()
    print(f"     Converted {valid:,} / {len(df):,} to EST")
    
    n_evses = result['evse_id'].nunique()
    n_stations = result['station_id'].nunique()
    print(f"     {n_evses} EVSEs → {n_stations} physical stations")
    
    return result


# Processing function mapping
PROCESSORS = {
    'ChargePoint': process_chargepoint,
    'ZEFNET': process_zefnet,
    'EVConnect': process_evconnect,
    'ElectricEra': process_electricera,
    'Kempower': process_kempower,
}


# =============================================================================
# Main Processing Functions
# =============================================================================

def load_and_process_all_providers(excel_path):
    """Load and process all provider sheets from Excel file."""
    print("\n" + "="*60)
    print("Loading and Processing All Providers")
    print("• ChargePoint: Filtered to DC Fast only")
    print("• All: Aggregated to physical station locations")
    print("• All times converted to EST")
    print("="*60)
    
    all_sessions = []
    xl = pd.ExcelFile(excel_path)
    
    for provider_key, sheet_name in SHEET_NAMES.items():
        if sheet_name in xl.sheet_names:
            print(f"\n {provider_key} (sheet: '{sheet_name}')")
            
            # Load sheet
            df = pd.read_excel(xl, sheet_name=sheet_name)
            print(f"   Loaded: {len(df):,} rows")
            
            # Process with provider-specific function
            processor = PROCESSORS[provider_key]
            processed = processor(df)
            
            if len(processed) == 0:
                print(f"    No valid sessions after processing")
                continue
            
            # Drop rows with missing critical fields
            before = len(processed)
            processed = processed.dropna(subset=['station_id', 'start_time'])
            after = len(processed)
            if before != after:
                print(f"   Dropped {before - after} rows with missing data")
            print(f"   ✓ Final: {after:,} valid sessions")
            
            all_sessions.append(processed)
        else:
            print(f"\n Sheet '{sheet_name}' not found for {provider_key}")
    
    # Combine all
    combined = pd.concat(all_sessions, ignore_index=True)
    
    print(f"\n{'='*60}")
    print(f" Total combined: {len(combined):,} sessions")
    print(f" Unique physical stations: {combined['station_id'].nunique()}")
    print(f" All times in EST")
    
    return combined


def aggregate_to_hourly(df):
    """Aggregate session data to hourly time series per station."""
    print("\n" + "="*60)
    print("Aggregating to Hourly Resolution (EST)")
    print("="*60)
    
    # Floor start time to hour
    df['hour'] = df['start_time'].dt.floor('H')
    
    # Aggregate per STATION (not EVSE) per hour
    # This naturally combines multiple EVSEs at the same station
    hourly = df.groupby(['station_id', 'hour']).agg({
        'energy_kwh': 'sum',
        'start_time': 'count',  # session count
        'evse_id': 'nunique',   # number of EVSEs used
        'provider': 'first',
        'latitude': 'first',
        'longitude': 'first',
        'city': 'first',
        'state': 'first',
        'station_name': 'first',
    }).reset_index()
    
    hourly = hourly.rename(columns={
        'start_time': 'session_count',
        'evse_id': 'evses_active'
    })
    
    print(f" Created {len(hourly):,} hourly records")
    print(f" Unique stations: {hourly['station_id'].nunique()}")
    
    return hourly


def compute_station_metadata(df, hourly_df):
    """Compute station metadata including opening times and EVSE counts."""
    print("\n" + "="*60)
    print("Computing Station Metadata")
    print("="*60)
    
    # Aggregate by station
    meta = df.groupby('station_id').agg({
        'start_time': ['min', 'max', 'count'],
        'energy_kwh': 'sum',
        'evse_id': 'nunique',  # Number of unique EVSEs at this station
        'provider': 'first',
        'latitude': 'first',
        'longitude': 'first',
        'city': 'first',
        'state': 'first',
        'station_name': 'first',
    }).reset_index()
    
    # Flatten columns
    meta.columns = ['station_id', 'open_time', 'last_time', 'total_sessions',
                    'total_energy_kwh', 'num_evses', 'provider', 'latitude', 'longitude',
                    'city', 'state', 'station_name']
    
    # Compute operational metrics
    meta['operational_days'] = (meta['last_time'] - meta['open_time']).dt.days
    meta['operational_years'] = meta['operational_days'] / 365.25
    
    # Compute average sessions per EVSE (utilization metric)
    meta['sessions_per_evse'] = meta['total_sessions'] / meta['num_evses']
    
    # Filter by minimum sessions
    before = len(meta)
    meta = meta[meta['total_sessions'] >= MIN_SESSIONS].reset_index(drop=True)
    after = len(meta)
    
    print(f" {after} stations (filtered from {before}, min {MIN_SESSIONS} sessions)")
    print(f"  Date range (EST): {meta['open_time'].min()} to {meta['last_time'].max()}")
    
    # Provider breakdown
    print(f"\n  Stations by provider:")
    for prov, count in meta['provider'].value_counts().items():
        evses = meta[meta['provider'] == prov]['num_evses'].sum()
        print(f"    • {prov}: {count} stations, {evses} EVSEs")
    
    # EVSE distribution
    print(f"\n  EVSEs per station:")
    print(f"    • Min: {meta['num_evses'].min()}")
    print(f"    • Max: {meta['num_evses'].max()}")
    print(f"    • Mean: {meta['num_evses'].mean():.1f}")
    
    # Age breakdown
    print(f"\n  Operational age:")
    print(f"    • Min: {meta['operational_years'].min():.2f} years")
    print(f"    • Max: {meta['operational_years'].max():.2f} years")
    print(f"    • Mean: {meta['operational_years'].mean():.2f} years")
    
    return meta


def build_tensors(hourly_df, meta):
    """Build PyTorch-ready tensors."""
    print("\n" + "="*60)
    print("Building Tensors")
    print("="*60)
    
    # Filter hourly data to only include valid stations
    valid_stations = set(meta['station_id'])
    hourly_df = hourly_df[hourly_df['station_id'].isin(valid_stations)].copy()
    
    # Station and time indices
    stations = sorted(meta['station_id'].unique())
    station_to_idx = {s: i for i, s in enumerate(stations)}
    N = len(stations)
    
    time_min = hourly_df['hour'].min()
    time_max = hourly_df['hour'].max()
    time_index = pd.date_range(start=time_min, end=time_max, freq='H')
    time_to_idx = {t: i for i, t in enumerate(time_index)}
    T = len(time_index)
    
    print(f"  Stations (N): {N}")
    print(f"  Time steps (T): {T:,}")
    print(f"  Time range (EST): {time_min} to {time_max}")
    
    # Initialize tensors
    Y = np.zeros((T, N), dtype=np.float32)  # Target (session count)
    M = np.zeros((T, N), dtype=np.float32)  # Mask
    
    # Fill tensors
    print("  Filling tensors...")
    for _, row in tqdm(hourly_df.iterrows(), total=len(hourly_df), desc="  "):
        sid = row['station_id']
        if sid not in station_to_idx:
            continue
        t = row['hour']
        if t not in time_to_idx:
            continue
            
        i = station_to_idx[sid]
        j = time_to_idx[t]
        
        Y[j, i] = row['session_count']
        M[j, i] = 1.0
    
    # Set mask based on station open times
    print("  Setting observation mask (pre-opening = 0)...")
    for _, station in meta.iterrows():
        sid = station['station_id']
        if sid not in station_to_idx:
            continue
        i = station_to_idx[sid]
        open_time = station['open_time']
        if pd.isna(open_time):
            continue
        open_hour = open_time.floor('H')
        if open_hour in time_to_idx:
            open_idx = time_to_idx[open_hour]
            M[:open_idx, i] = 0
    
    # Create time features (EST-based)
    print("  Creating time features (EST)...")
    hour_of_day = time_index.hour
    day_of_week = time_index.dayofweek
    month = time_index.month
    
    time_features = np.stack([
        np.sin(2 * np.pi * hour_of_day / 24),
        np.cos(2 * np.pi * hour_of_day / 24),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7),
        (day_of_week >= 5).astype(float),  # is_weekend
        np.sin(2 * np.pi * month / 12),
        np.cos(2 * np.pi * month / 12),
    ], axis=1).astype(np.float32)
    
    # Create station features (including num_evses)
    print("  Creating station features...")
    station_features = []
    for sid in stations:
        station_row = meta[meta['station_id'] == sid].iloc[0]
        features = [
            station_row['num_evses'],
            station_row['operational_years'],
            station_row['latitude'] if pd.notna(station_row['latitude']) else 0,
            station_row['longitude'] if pd.notna(station_row['longitude']) else 0,
        ]
        station_features.append(features)
    station_features = np.array(station_features, dtype=np.float32)
    
    print(f"\n Y shape: {Y.shape} (Time × Stations)")
    print(f" M shape: {M.shape}")
    print(f" Mask coverage: {M.sum() / M.size * 100:.1f}%")
    print(f" Time features: {time_features.shape}")
    print(f" Station features: {station_features.shape}")
    
    return {
        'Y': Y,
        'M': M,
        'time_features': time_features,
        'station_features': station_features,
        'stations': stations,
        'station_to_idx': station_to_idx,
        'time_index': time_index,
    }


def build_adjacency(meta, threshold_km=15.0, sigma=5.0):
    """Build adjacency matrices."""
    print("\n" + "="*60)
    print("Building Adjacency Matrices")
    print("="*60)
    
    from math import radians, sin, cos, sqrt, atan2
    
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        return 2 * R * atan2(sqrt(a), sqrt(1-a))
    
    N = len(meta)
    coords = meta[['latitude', 'longitude']].values
    valid_coords = ~np.isnan(coords).any(axis=1)
    
    print(f"  Stations with coordinates: {valid_coords.sum()} / {N}")
    
    # Distance-based adjacency
    A_dist = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i != j and valid_coords[i] and valid_coords[j]:
                d = haversine(coords[i,0], coords[i,1], coords[j,0], coords[j,1])
                if d < threshold_km:
                    A_dist[i, j] = np.exp(-d**2 / (2 * sigma**2))
    
    # Provider-based adjacency
    providers = meta['provider'].values
    A_prov = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i != j and providers[i] == providers[j]:
                A_prov[i, j] = 1.0
    
    # Normalize
    for A in [A_dist, A_prov]:
        row_sum = A.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        A /= row_sum
    
    print(f" A_distance: {(A_dist > 0).sum():,} edges")
    print(f" A_provider: {(A_prov > 0).sum():,} edges")
    
    return {'A_distance': A_dist, 'A_provider': A_prov}


# =============================================================================
# Main
# =============================================================================

def main():
    print("="*60)
    print("   EV_GNN Data Preprocessing Pipeline v3")
    print("="*60)
    print("\n Key Changes:")
    print("   • ChargePoint filtered to DC Fast ONLY")
    print("   • EVSEs aggregated to physical stations")
    print("   • All times → EST")
    
    # Setup
    setup_pytz()
    
    # Create output directories
    os.makedirs(f"{PROCESSED_DIR}/unified", exist_ok=True)
    os.makedirs(f"{PROCESSED_DIR}/hourly", exist_ok=True)
    os.makedirs(f"{PROCESSED_DIR}/tensors", exist_ok=True)
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    
    # 1. Load and process
    sessions_df = load_and_process_all_providers(EXCEL_FILE)
    sessions_df.to_csv(f"{PROCESSED_DIR}/unified/all_sessions.csv", index=False)
    print(f"\n Saved: {PROCESSED_DIR}/unified/all_sessions.csv")
    
    # 2. Aggregate to hourly
    hourly_df = aggregate_to_hourly(sessions_df)
    hourly_df.to_csv(f"{PROCESSED_DIR}/hourly/hourly_data.csv", index=False)
    print(f" Saved: {PROCESSED_DIR}/hourly/hourly_data.csv")
    
    # 3. Metadata
    meta = compute_station_metadata(sessions_df, hourly_df)
    meta.to_csv(f"{PROCESSED_DIR}/unified/station_metadata.csv", index=False)
    print(f" Saved: {PROCESSED_DIR}/unified/station_metadata.csv")
    
    # 4. Tensors
    tensors = build_tensors(hourly_df, meta)
    
    np.savez(
        f"{PROCESSED_DIR}/tensors/data.npz",
        Y=tensors['Y'],
        M=tensors['M'],
        time_features=tensors['time_features'],
        station_features=tensors['station_features'],
        stations=np.array(tensors['stations']),
    )
    
    torch.save({
        'Y': torch.from_numpy(tensors['Y']),
        'M': torch.from_numpy(tensors['M']),
        'time_features': torch.from_numpy(tensors['time_features']),
        'station_features': torch.from_numpy(tensors['station_features']),
        'stations': tensors['stations'],
        'station_to_idx': tensors['station_to_idx'],
    }, f"{PROCESSED_DIR}/tensors/data.pt")
    
    print(f" Saved: {PROCESSED_DIR}/tensors/data.npz")
    print(f" Saved: {PROCESSED_DIR}/tensors/data.pt")
    
    # 5. Adjacency
    adj = build_adjacency(meta)
    
    np.savez(f"{GRAPHS_DIR}/adjacency.npz", **adj)
    torch.save({k: torch.from_numpy(v) for k, v in adj.items()}, f"{GRAPHS_DIR}/adjacency.pt")
    
    print(f" Saved: {GRAPHS_DIR}/adjacency.npz")
    print(f" Saved: {GRAPHS_DIR}/adjacency.pt")
    
    # Summary
    print("\n" + "="*60)
    print("    Preprocessing Complete!")
    print("="*60)
    print(f"\n Summary:")
    print(f"   • Total sessions: {len(sessions_df):,}")
    print(f"   • Physical stations: {len(meta)}")
    print(f"   • Total EVSEs: {meta['num_evses'].sum():.0f}")
    print(f"   • Time steps: {tensors['Y'].shape[0]:,}")
    print(f"   • Tensor shape: {tensors['Y'].shape}")
    print(f"   • Charger type: DC Fast only ✓")
    print(f"   • Timezone: EST ✓")
    
    print(f"\n Stations by provider:")
    for prov, grp in meta.groupby('provider'):
        print(f"   • {prov}: {len(grp)} stations ({grp['num_evses'].sum():.0f} EVSEs)")


if __name__ == "__main__":
    main()
