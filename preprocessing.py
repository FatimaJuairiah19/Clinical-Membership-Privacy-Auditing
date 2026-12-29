"""
Common preprocessing module for the
Clinical Membership Privacy research project.
"""

import pandas as pd
import numpy as np

def load_dataset(file_path):
    """Load the eICU patient dataset."""
    return pd.read_csv(file_path)

def inspect_dataset(df):
    """Generate a column-level data quality summary."""

    summary = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Non-Null Count": df.notna().sum(),
        "Missing Count": df.isna().sum(),
        "Missing (%)": (df.isna().mean() * 100).round(2),
        "Unique Values": df.nunique()
    })

    return summary

def print_dataset_overview(df):
    """Print overall dataset and patient-level statistics."""

    n_patients = df["uniquepid"].nunique()
    n_icu_stays = df["patientunitstayid"].nunique()

    print("=" * 55)
    print("DATASET OVERVIEW")
    print("=" * 55)

    print(f"Total records:                 {len(df):,}")
    print(f"Total variables:               {df.shape[1]}")
    print(f"Unique patients:               {n_patients:,}")
    print(f"Unique ICU stays:              {n_icu_stays:,}")
    print(f"Unique hospital stays:         {df['patienthealthsystemstayid'].nunique():,}")
    print(f"Average ICU stays per patient: {n_icu_stays / n_patients:.2f}")
    print(f"Number of hospitals:           {df['hospitalid'].nunique()}")
    print(f"Number of wards:               {df['wardid'].nunique()}")
    print(f"Number of ICU types:           {df['unittype'].nunique()}")
    print(f"APACHE diagnosis categories:   {df['apacheadmissiondx'].nunique()}")

    print("=" * 55)

def validate_record_structure(df):
    """Check duplicate records and missing identifiers."""

    print("=" * 55)
    print("RECORD STRUCTURE VALIDATION")
    print("=" * 55)

    print(f"Duplicate rows:             {df.duplicated().sum():,}")
    print(f"Duplicate ICU stay IDs:     {df['patientunitstayid'].duplicated().sum():,}")
    print(f"Missing ICU stay IDs:       {df['patientunitstayid'].isna().sum():,}")
    print(f"Missing hospital stay IDs:  {df['patienthealthsystemstayid'].isna().sum():,}")
    print(f"Missing patient IDs:        {df['uniquepid'].isna().sum():,}")

    print("=" * 55)
    
def inspect_categorical_values(df):
    """Inspect categorical values and their frequencies."""

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for col in categorical_columns:
        print("=" * 55)
        print(f"Column: {col}")
        print(f"Unique values: {df[col].nunique()}")
        print(f"Missing values: {df[col].isna().sum():,}")
        print("-" * 55)

        print(df[col].value_counts(dropna=False).head(20))
        print()   

def inspect_numerical_values(df):
    """Generate descriptive statistics for numerical variables."""

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns

    summary = df[numerical_columns].describe(
        percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    ).T

    return summary.round(2)

def validate_numerical_values(df):
    """Identify potentially invalid numerical values."""

    checks = {
        "Admission height <= 0 cm":
            (df["admissionheight"] <= 0),

        "Admission height > 250 cm":
            (df["admissionheight"] > 250),

        "Admission weight <= 0 kg":
            (df["admissionweight"] <= 0),

        "Admission weight > 300 kg":
            (df["admissionweight"] > 300),

        "Discharge weight <= 0 kg":
            (df["dischargeweight"] <= 0),

        "Discharge weight > 300 kg":
            (df["dischargeweight"] > 300),

        "Positive hospital admission offset":
            (df["hospitaladmitoffset"] > 0),

        "Negative hospital discharge offset":
            (df["hospitaldischargeoffset"] < 0),

        "Negative ICU stay duration":
            (df["unitdischargeoffset"] < 0),

        "Zero ICU stay duration":
            (df["unitdischargeoffset"] == 0),

        "ICU stay duration > 365 days":
            (df["unitdischargeoffset"] > 365 * 24 * 60),

        "Hospital discharge before ICU discharge":
            (df["hospitaldischargeoffset"] <
             df["unitdischargeoffset"]),

        "Invalid ICU visit number":
            (df["unitvisitnumber"] < 1)
    }

    summary = pd.DataFrame([
        {
            "Validation Check": name,
            "Affected Records": mask.sum(),
            "Percentage (%)": round(mask.mean() * 100, 4)
        }
        for name, mask in checks.items()
    ])

    return summary

def inspect_temporal_inconsistencies(df):
    """Investigate hospital discharge before ICU discharge."""

    temporal_inconsistency = df[
        df["hospitaldischargeoffset"] < df["unitdischargeoffset"]
    ].copy()

    temporal_inconsistency["difference_minutes"] = (
        temporal_inconsistency["unitdischargeoffset"]
        - temporal_inconsistency["hospitaldischargeoffset"]
    )

    print("=" * 55)
    print("TEMPORAL INCONSISTENCY ANALYSIS")
    print("=" * 55)

    print(f"Affected records: {len(temporal_inconsistency):,}")
    print(
        f"Affected patients: "
        f"{temporal_inconsistency['uniquepid'].nunique():,}"
    )

    summary = temporal_inconsistency["difference_minutes"].describe(
        percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    )

    return temporal_inconsistency, summary


def remove_invalid_records(df):
    """Exclude records based on predefined study criteria."""

    exclusion_rules = {
        "Invalid admission height": (
            (df["admissionheight"] <= 0) |
            (df["admissionheight"] > 250)
        ),

        "Invalid admission weight": (
            (df["admissionweight"] <= 0) |
            (df["admissionweight"] > 300)
        ),

        "Invalid discharge weight": (
            (df["dischargeweight"] <= 0) |
            (df["dischargeweight"] > 300)
        ),

        "Negative ICU stay duration": (
            df["unitdischargeoffset"] < 0
        ),
    }

    exclusion_mask = pd.Series(False, index=df.index)

    print("=" * 55)
    print("RECORD EXCLUSION SUMMARY")
    print("=" * 55)

    for name, mask in exclusion_rules.items():
        print(f"{name}: {mask.sum():,}")
        exclusion_mask |= mask

    df_clean = df.loc[~exclusion_mask].copy()

    print("-" * 55)
    print(f"Original records: {len(df):,}")
    print(f"Total removed records: {exclusion_mask.sum():,}")
    print(f"Remaining records: {len(df_clean):,}")
    print(
        f"Percentage removed: "
        f"{exclusion_mask.mean() * 100:.4f}%"
    )

    print(
        f"Affected patients: "
        f"{df.loc[exclusion_mask, 'uniquepid'].nunique():,}"
    )

    print("=" * 55)

    return df_clean


def inspect_cleaning_impact(df, df_clean):
    """Assess the impact of cleaning on patient representation."""

    original_counts = df.groupby("uniquepid").size()

    cleaned_counts = (
        df_clean.groupby("uniquepid").size()
        .reindex(original_counts.index, fill_value=0)
    )

    print("=" * 55)
    print("PATIENT-LEVEL CLEANING IMPACT")
    print("=" * 55)

    print(f"Original patients: {len(original_counts):,}")

    print(
        f"Remaining patients: "
        f"{(cleaned_counts > 0).sum():,}"
    )

    print(
        f"Completely removed patients: "
        f"{(cleaned_counts == 0).sum():,}"
    )

    print(
        f"Patients partially affected: "
        f"{((cleaned_counts < original_counts) & (cleaned_counts > 0)).sum():,}"
    )

    print(
        f"Original repeated-stay patients: "
        f"{(original_counts > 1).sum():,}"
    )

    print(
        f"Remaining repeated-stay patients: "
        f"{(cleaned_counts > 1).sum():,}"
    )

    print(
        f"Repeated-stay patients becoming single-stay: "
        f"{((original_counts > 1) & (cleaned_counts == 1)).sum():,}"
    )

    print("=" * 55)


def inspect_age_values(df):
    """Inspect distinct age values before numerical conversion."""

    print("=" * 55)
    print("AGE VALUE INSPECTION")
    print("=" * 55)

    print(f"Data type: {df['age'].dtype}")
    print(f"Missing values: {df['age'].isna().sum():,}")
    print(f"Unique values: {df['age'].nunique()}")

    print("\nDistinct age values:")
    print(sorted(df["age"].dropna().astype(str).unique()))

    print("=" * 55) 


def clean_age(df):
    """Convert top-coded age values to numerical format."""

    df_clean = df.copy()

    top_coded_count = (df_clean["age"] == "> 89").sum()

    df_clean["age"] = pd.to_numeric(
        df_clean["age"].replace("> 89", "90"),
        errors="raise"
    )

    print("=" * 55)
    print("AGE CLEANING SUMMARY")
    print("=" * 55)

    print(f"Top-coded ages converted: {top_coded_count:,}")
    print(f"Data type: {df_clean['age'].dtype}")
    print(f"Minimum age: {df_clean['age'].min()}")
    print(f"Maximum age: {df_clean['age'].max()}")
    print(f"Missing ages: {df_clean['age'].isna().sum():,}")

    print("=" * 55)

    return df_clean  

    
def clean_categorical_values(df):
    """Handle missing categorical values."""

    df_clean = df.copy()
    
    categorical_columns = [
      "gender",
      "ethnicity",
      "apacheadmissiondx",
      "hospitaladmitsource",
      "unitadmitsource",
      "unitdischargelocation",
      "hospitaldischargelocation",
      "hospitaldischargestatus"
    ]

    print("=" * 55)
    print("CATEGORICAL CLEANING SUMMARY")
    print("=" * 55)

    for col in categorical_columns:
        missing_count = df_clean[col].isna().sum()

        df_clean[col] = df_clean[col].fillna("Missing")

        print(f"{col}: {missing_count:,} missing values handled")

    print("-" * 55)
    print(f"Remaining records: {len(df_clean):,}")
    print("=" * 55)

    return df_clean 


def validate_time_values(df):
    """Validate time-of-day variables."""

    time_columns = [
        "hospitaladmittime24",
        "hospitaldischargetime24",
        "unitadmittime24",
        "unitdischargetime24"
    ]

    print("=" * 55)
    print("TIME FORMAT VALIDATION")
    print("=" * 55)

    for col in time_columns:

        parsed_time = pd.to_datetime(
            df[col],
            format="%H:%M:%S",
            errors="coerce"
        )

        invalid_mask = (
            parsed_time.isna() & df[col].notna()
        )

        print(f"\nColumn: {col}")
        print(f"Data type: {df[col].dtype}")
        print(f"Unique values: {df[col].nunique():,}")
        print(f"Missing values: {df[col].isna().sum():,}")
        print(f"Invalid time values: {invalid_mask.sum():,}")

        print("\nSample values:")
        print(df[col].dropna().head(5).tolist())

        if invalid_mask.any():
            print("\nExamples of invalid values:")
            print(
                df.loc[invalid_mask, col]
                .value_counts()
                .head(10)
            )

    print("=" * 55)


def encode_time_features(df):
    """Generate cyclical features for time-of-day variables."""

    import numpy as np

    df_clean = df.copy()

    time_columns = [
        "hospitaladmittime24",
        "hospitaldischargetime24",
        "unitadmittime24",
        "unitdischargetime24"
    ]

    print("=" * 55)
    print("CYCLICAL TIME ENCODING")
    print("=" * 55)

    for col in time_columns:

        parsed_time = pd.to_datetime(
            df_clean[col],
            format="%H:%M:%S",
            errors="raise"
        )

        seconds = (
            parsed_time.dt.hour * 3600
            + parsed_time.dt.minute * 60
            + parsed_time.dt.second
        )

        df_clean[f"{col}_sin"] = np.sin(
            2 * np.pi * seconds / 86400
        )

        df_clean[f"{col}_cos"] = np.cos(
            2 * np.pi * seconds / 86400
        )

        print(f"{col}: sine and cosine features created")

    print("-" * 55)
    print(f"Remaining records: {len(df_clean):,}")
    print(f"Total columns: {df_clean.shape[1]}")
    print("=" * 55)

    return df_clean


def clean_mortality_target(df):
    """Remove missing mortality labels and encode the target."""

    df_clean = df.copy()

    original_count = len(df_clean)
    missing_count = df_clean["unitdischargestatus"].isna().sum()

    # Remove records with missing target values
    df_clean = df_clean.dropna(
        subset=["unitdischargestatus"]
    ).copy()

    # Validate remaining target values
    if not df_clean["unitdischargestatus"].isin(
        ["Alive", "Expired"]
    ).all():
        raise ValueError("Unexpected mortality target values.")

    # Encode mortality target
    df_clean["unitdischargestatus"] = (
        df_clean["unitdischargestatus"]
        .map({"Alive": 0, "Expired": 1})
        .astype(int)
    )

    print("=" * 55)
    print("MORTALITY TARGET CLEANING")
    print("=" * 55)

    print(f"Original records: {original_count:,}")
    print(f"Missing target records removed: {missing_count:,}")
    print(f"Remaining records: {len(df_clean):,}")

    print("\nTarget distribution:")
    print(df_clean["unitdischargestatus"].value_counts())

    print("\nTarget distribution (%):")
    print(
        df_clean["unitdischargestatus"]
        .value_counts(normalize=True)
        .mul(100)
        .round(4)
    )

    print("=" * 55)

    return df_clean    