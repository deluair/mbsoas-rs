#![forbid(unsafe_code)]
//! Readers for the Federal Reserve nominal yield curve panel.

use mbsoas_core::YieldCurve;
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path};

/// Dated curves, with missing dates explicitly retained as gaps.
pub type History = BTreeMap<String, Option<YieldCurve>>;

fn valid_date(date: &str) -> bool {
    if date.len() != 10
        || !date.is_ascii()
        || &date[4..5] != "-"
        || &date[7..8] != "-"
        || !date
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit())
    {
        return false;
    }
    let y = date[..4].parse::<u32>().unwrap_or(0);
    let m = date[5..7].parse::<usize>().unwrap_or(0);
    let d = date[8..].parse::<u32>().unwrap_or(0);
    let leap = y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    y > 0
        && (1..=12).contains(&m)
        && d > 0
        && d <= [
            31,
            28 + u32::from(leap),
            31,
            30,
            31,
            30,
            31,
            31,
            30,
            31,
            30,
            31,
        ][m - 1]
}

fn insert(
    history: &mut History,
    date: &str,
    values: impl Iterator<Item = String>,
) -> Result<(), String> {
    if !valid_date(date) || history.contains_key(date) {
        return Err(format!("invalid or duplicate Date {date:?}"));
    }
    let mut years = Vec::new();
    let mut yields = Vec::new();
    for (i, raw) in values.enumerate() {
        let value = raw.trim();
        if matches!(
            value.to_ascii_lowercase().as_str(),
            "" | "na" | "nan" | "null" | "n/a" | "."
        ) {
            continue;
        }
        let rate = value
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("{date}: invalid SVENY{:02} value {value:?}", i + 1))?;
        years.push((i + 1) as f64);
        yields.push(rate / 100.0);
    }
    // Interpolate isolated internal gaps. Never extrapolate a missing wing
    // across the historical book.
    let curve = if years.first() == Some(&1.0) && years.last() == Some(&30.0) {
        Some(YieldCurve::new(years, yields).map_err(|e| e.to_string())?)
    } else {
        None
    };
    history.insert(date.to_owned(), curve);
    Ok(())
}

/// Read GSW CSV (including the Fed preamble) or a JSON array of records.
/// SVENY01 through SVENY30 are continuously compounded percentage yields.
pub fn read_history(path: &Path) -> Result<History, String> {
    let input = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let input = input.trim_start_matches('\u{feff}').trim_start();
    let keys: Vec<_> = (1..=30).map(|i| format!("SVENY{i:02}")).collect();
    let mut history = History::new();
    if input.starts_with('[') {
        let rows: Vec<Value> = serde_json::from_str(input).map_err(|e| e.to_string())?;
        for row in rows {
            let date = row["Date"].as_str().ok_or("missing Date")?;
            insert(
                &mut history,
                date,
                keys.iter().map(|key| match &row[key] {
                    Value::String(s) => s.clone(),
                    value => value.to_string(),
                }),
            )?;
        }
    } else {
        let body = input
            .split_once("\nDate,")
            .filter(|_| input.starts_with("\"Note:"))
            .map_or(input, |(prefix, _)| &input[prefix.len() + 1..]);
        let mut reader = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(body.as_bytes());
        let headers = reader.headers().map_err(|e| e.to_string())?;
        let column = |key: &str| headers.iter().position(|h| h == key);
        let date = column("Date").ok_or("missing Date column")?;
        let cols: Vec<_> = keys.iter().map(|k| column(k)).collect();
        if headers
            .iter()
            .enumerate()
            .any(|(i, h)| column(h) != Some(i))
        {
            return Err("duplicate CSV header".into());
        }
        for record in reader.records() {
            let row = record.map_err(|e| e.to_string())?;
            insert(
                &mut history,
                &row[date],
                cols.iter()
                    .map(|idx| idx.map_or_else(String::new, |i| row[i].to_owned())),
            )?;
        }
    }
    if !history.values().any(Option::is_some) {
        return Err("no dates with valid 1Y and 30Y yields".into());
    }
    Ok(history)
}

mod attribution;
pub use attribution::attribution;
