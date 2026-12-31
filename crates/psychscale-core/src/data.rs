//! Native CSV and JSON ingestion with real-world missing-value handling (`NA`, `NaN`,
//! blank, `null`, Stata `.` / `.a`..`.z`) and column selection by name or index.

use crate::error::{PsychError, Result};
use crate::linalg::Matrix;
use std::fs;
use std::path::Path;

/// Strategy for handling missing (`NaN` / `NA`) entries in empirical survey datasets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingHandling {
    /// Drop any observation (row) containing one or more missing values (SPSS / Stata default).
    Listwise,
    /// Compute each pairwise statistic (`Cov(X_i, X_j)`, `Corr(X_i, X_j)`) over all observations
    /// where both variables `i` and `j` are finite.
    Pairwise,
}

/// Summary of missingness in a loaded [`DataTable`].
#[derive(Debug, Clone)]
pub struct MissingSummary {
    pub nrows: usize,
    pub ncols: usize,
    pub total_cells: usize,
    pub total_missing: usize,
    pub complete_rows: usize,
    pub missing_per_col: Vec<usize>,
}

/// Tabular numeric dataset with optional column headers and `f64::NAN` for missing values.
#[derive(Debug, Clone)]
pub struct DataTable {
    pub headers: Vec<String>,
    pub nrows: usize,
    pub ncols: usize,
    /// Row-major values (`nrows * ncols`); missing cells are stored as `f64::NAN`.
    pub values: Vec<f64>,
}

/// Parse a single RFC-4180 CSV line supporting double-quoted fields and escaped `""`.
fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else {
            match c {
                '"' if cur.is_empty() => in_quotes = true,
                ',' => {
                    fields.push(cur.trim().to_string());
                    cur.clear();
                }
                '\r' => {}
                _ => cur.push(c),
            }
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

/// Returns `true` if a trimmed CSV token represents a missing value across R, SPSS, Python, and Stata.
#[inline]
pub fn is_missing_token(tok: &str) -> bool {
    if tok.is_empty()
        || tok.eq_ignore_ascii_case("na")
        || tok.eq_ignore_ascii_case("nan")
        || tok.eq_ignore_ascii_case("null")
        || tok.eq_ignore_ascii_case("none")
        || tok == "."
    {
        return true;
    }
    // Stata extended missing values `.a`..`.z`
    let b = tok.as_bytes();
    b.len() == 2 && b[0] == b'.' && b[1].is_ascii_alphabetic()
}

fn parse_cell(tok: &str) -> std::result::Result<f64, ()> {
    if is_missing_token(tok) {
        return Ok(f64::NAN);
    }
    match tok.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        Ok(_) => Ok(f64::NAN),
        Err(_) => Err(()),
    }
}

impl DataTable {
    /// Load a numeric [`DataTable`] from CSV text.
    ///
    /// - Automatically detects a header row if any cell in the first non-empty line is non-numeric.
    /// - If `select_cols` is `Some(&[...])`, selects only those columns by exact header name
    ///   (case-sensitive first, then case-insensitive) or 0-based column index. Non-selected
    ///   columns may contain arbitrary string values (e.g., hospital names, state codes).
    /// - Missing cells (`""`, `NA`, `NaN`, `null`, `.`, `.a`..`.z`) become `f64::NAN`.
    pub fn from_csv_str(text: &str, select_cols: Option<&[&str]>) -> Result<Self> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .peekable();

        let first_line = lines.next().ok_or_else(|| {
            PsychError::InvalidDimensions("CSV input is empty".into())
        })?;
        let first_fields = parse_csv_line(first_line);
        let total_cols = first_fields.len();
        if total_cols == 0 {
            return Err(PsychError::InvalidDimensions("CSV has zero columns".into()));
        }

        // Heuristic header detection: if any field in row 0 fails numeric/missing parse, treat as header.
        let has_header = first_fields.iter().any(|f| !is_missing_token(f) && f.parse::<f64>().is_err());

        let raw_headers: Vec<String> = if has_header {
            first_fields.clone()
        } else {
            (0..total_cols).map(|i| format!("V{}", i + 1)).collect()
        };

        // Resolve column selection
        let col_indices: Vec<usize> = match select_cols {
            None => (0..total_cols).collect(),
            Some(specs) => {
                if specs.is_empty() {
                    return Err(PsychError::InvalidParameter(
                        "select_cols cannot be empty".into(),
                    ));
                }
                let mut idxs = Vec::with_capacity(specs.len());
                for &spec in specs {
                    let trimmed = spec.trim();
                    if let Some(pos) = raw_headers.iter().position(|h| h == trimmed) {
                        idxs.push(pos);
                    } else if let Some(pos) = raw_headers
                        .iter()
                        .position(|h| h.eq_ignore_ascii_case(trimmed))
                    {
                        idxs.push(pos);
                    } else if let Ok(i) = trimmed.parse::<usize>()
                        && i < total_cols
                    {
                        idxs.push(i);
                    } else {
                        return Err(PsychError::InvalidParameter(format!(
                            "column '{trimmed}' not found in CSV headers {:?}",
                            raw_headers
                        )));
                    }
                }
                idxs
            }
        };

        let headers: Vec<String> = col_indices.iter().map(|&i| raw_headers[i].clone()).collect();
        let ncols = col_indices.len();
        let mut values: Vec<f64> = Vec::new();
        let mut nrows = 0usize;

        let mut push_fields = |fields: &[String], line_no: usize| -> Result<()> {
            if fields.len() < total_cols {
                return Err(PsychError::InvalidDimensions(format!(
                    "CSV line {line_no} has {} fields, expected {total_cols}",
                    fields.len()
                )));
            }
            for &ci in &col_indices {
                let tok = &fields[ci];
                let v = parse_cell(tok).map_err(|_| {
                    PsychError::NonFiniteData(format!(
                        "non-numeric token '{tok}' at line {line_no}, column '{}'",
                        raw_headers[ci]
                    ))
                })?;
                values.push(v);
            }
            nrows += 1;
            Ok(())
        };

        if !has_header {
            push_fields(&first_fields, 1)?;
        }
        for (idx, line) in lines.enumerate() {
            let fields = parse_csv_line(line);
            push_fields(&fields, idx + 2)?;
        }

        if nrows == 0 {
            return Err(PsychError::InvalidDimensions(
                "CSV contains header only and zero data rows".into(),
            ));
        }

        Ok(Self {
            headers,
            nrows,
            ncols,
            values,
        })
    }

    /// Load a numeric [`DataTable`] from a CSV file on disk.
    pub fn from_csv_file<P: AsRef<Path>>(path: P, select_cols: Option<&[&str]>) -> Result<Self> {
        let p = path.as_ref();
        let text = fs::read_to_string(p).map_err(|e| {
            PsychError::InvalidParameter(format!("failed to read '{}': {e}", p.display()))
        })?;
        Self::from_csv_str(&text, select_cols)
    }

    /// Load a numeric [`DataTable`] from JSON text.
    ///
    /// Supports:
    /// - 2D array: `[[1.0, 2.0, null], [3.0, 4.0, 5.0]]`
    /// - Object containing `"data"` or `"matrix"` 2D array and optional `"headers"` string array.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let s = text.trim();
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Err(PsychError::InvalidDimensions("JSON input is empty".into()));
        }

        let mut headers_opt: Option<Vec<String>> = None;
        let data_slice = if bytes[0] == b'[' {
            s
        } else if bytes[0] == b'{' {
            if let Some(h) = extract_json_string_array(s, "\"headers\"") {
                headers_opt = Some(h);
            }
            if let Some(arr) = extract_json_field_array(s, "\"data\"")
                .or_else(|| extract_json_field_array(s, "\"matrix\""))
            {
                arr
            } else {
                return Err(PsychError::InvalidParameter(
                    "JSON object must contain a \"data\" or \"matrix\" 2D array".into(),
                ));
            }
        } else {
            return Err(PsychError::InvalidParameter(
                "JSON input must start with '[' or '{'".into(),
            ));
        };

        let rows = parse_json_2d_f64(data_slice)?;
        if rows.is_empty() || rows[0].is_empty() {
            return Err(PsychError::InvalidDimensions(
                "JSON matrix must be non-empty".into(),
            ));
        }
        let nrows = rows.len();
        let ncols = rows[0].len();
        let mut values = Vec::with_capacity(nrows * ncols);
        for (i, row) in rows.iter().enumerate() {
            if row.len() != ncols {
                return Err(PsychError::InvalidDimensions(format!(
                    "JSON row {i} has length {}, expected {ncols}",
                    row.len()
                )));
            }
            values.extend_from_slice(row);
        }
        let headers = match headers_opt {
            Some(h) if h.len() == ncols => h,
            _ => (0..ncols).map(|i| format!("V{}", i + 1)).collect(),
        };
        Ok(Self {
            headers,
            nrows,
            ncols,
            values,
        })
    }

    /// Load a numeric [`DataTable`] from a JSON file on disk.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let p = path.as_ref();
        let text = fs::read_to_string(p).map_err(|e| {
            PsychError::InvalidParameter(format!("failed to read '{}': {e}", p.display()))
        })?;
        Self::from_json_str(&text)
    }

    /// Compute missingness counts across columns and complete rows.
    pub fn missing_summary(&self) -> MissingSummary {
        let mut missing_per_col = vec![0usize; self.ncols];
        let mut total_missing = 0usize;
        let mut complete_rows = 0usize;
        for r in 0..self.nrows {
            let row = &self.values[r * self.ncols..(r + 1) * self.ncols];
            let mut row_ok = true;
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    missing_per_col[c] += 1;
                    total_missing += 1;
                    row_ok = false;
                }
            }
            if row_ok {
                complete_rows += 1;
            }
        }
        MissingSummary {
            nrows: self.nrows,
            ncols: self.ncols,
            total_cells: self.nrows * self.ncols,
            total_missing,
            complete_rows,
            missing_per_col,
        }
    }

    /// Convert to a complete-case [`Matrix`] using listwise deletion, returning `(matrix, n_dropped)`.
    pub fn to_matrix_listwise(&self) -> Result<(Matrix, usize)> {
        let mut complete = Vec::with_capacity(self.values.len());
        let mut kept = 0usize;
        for r in 0..self.nrows {
            let row = &self.values[r * self.ncols..(r + 1) * self.ncols];
            if row.iter().all(|v| v.is_finite()) {
                complete.extend_from_slice(row);
                kept += 1;
            }
        }
        if kept == 0 {
            return Err(PsychError::InvalidDimensions(
                "listwise deletion removed all rows (zero complete cases)".into(),
            ));
        }
        let dropped = self.nrows - kept;
        Ok((Matrix::from_row_major(kept, self.ncols, complete)?, dropped))
    }

    /// Convert to a raw [`Matrix`] preserving `f64::NAN` entries (for pairwise missing routines).
    pub fn to_matrix_raw(&self) -> Result<Matrix> {
        Matrix::from_row_major(self.nrows, self.ncols, self.values.clone())
    }

    /// Convert to `Vec<Vec<Option<f64>>>` for [`crate::krippendorff_alpha`].
    pub fn to_optional_rows(&self) -> Vec<Vec<Option<f64>>> {
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            let row = &self.values[r * self.ncols..(r + 1) * self.ncols];
            out.push(
                row.iter()
                    .map(|&v| if v.is_finite() { Some(v) } else { None })
                    .collect(),
            );
        }
        out
    }
}

/// Apply listwise deletion to a [`Matrix`] that may contain `NaN` entries.
pub fn filter_listwise(data: &Matrix) -> Result<(Matrix, usize)> {
    let p = data.ncols;
    let mut out = Vec::with_capacity(data.data.len());
    let mut kept = 0usize;
    for r in 0..data.nrows {
        let row = data.row(r);
        if row.iter().all(|v| v.is_finite()) {
            out.extend_from_slice(row);
            kept += 1;
        }
    }
    if kept == 0 {
        return Err(PsychError::InvalidDimensions(
            "listwise deletion left zero complete observations".into(),
        ));
    }
    let dropped = data.nrows - kept;
    Ok((Matrix::from_row_major(kept, p, out)?, dropped))
}

fn find_matching_bracket(s: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (idx, ch) in s.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
        } else if ch == open {
            depth += 1;
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn extract_json_field_array<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let pos = s.find(key)?;
    let rest = &s[pos + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('[') {
        return None;
    }
    let end = find_matching_bracket(after, '[', ']')?;
    Some(&after[..=end])
}

fn extract_json_string_array(s: &str, key: &str) -> Option<Vec<String>> {
    let arr = extract_json_field_array(s, key)?;
    let inner = arr.strip_prefix('[')?.strip_suffix(']')?;
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    let mut escape = false;
    for ch in inner.chars() {
        if in_str {
            if escape {
                cur.push(ch);
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
                out.push(cur.clone());
                cur.clear();
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_str = true;
        }
    }
    Some(out)
}

fn parse_json_2d_f64(s: &str) -> Result<Vec<Vec<f64>>> {
    let trimmed = s.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| PsychError::InvalidParameter("expected JSON array '[...]'".into()))?
        .trim();

    let mut rows = Vec::new();
    let mut rest = inner;
    while !rest.is_empty() {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        if rest.is_empty() {
            break;
        }
        if !rest.starts_with('[') {
            return Err(PsychError::InvalidParameter(
                "expected nested JSON row array '[...]'".into(),
            ));
        }
        let end = find_matching_bracket(rest, '[', ']').ok_or_else(|| {
            PsychError::InvalidParameter("unterminated JSON row array".into())
        })?;
        let row_inner = &rest[1..end];
        let mut row = Vec::new();
        for tok in row_inner.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if t == "null" || t.eq_ignore_ascii_case("nan") {
                row.push(f64::NAN);
            } else {
                let v = t.parse::<f64>().map_err(|_| {
                    PsychError::NonFiniteData(format!("invalid JSON number '{t}'"))
                })?;
                row.push(v);
            }
        }
        rows.push(row);
        rest = &rest[end + 1..];
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csv_quoted_missing_and_col_select() {
        let csv = "id,name,x1,x2,x3\n\
                   1,\"Alpha, Inc.\",10.5,2.0,3.0\n\
                   2,\"Beta LLC\",NA,4.0,5.0\n\
                   3,\"Gamma\",7.0,.,9.0\n\
                   4,\"Delta\",8.0,6.0,1.0\n";
        let dt = DataTable::from_csv_str(csv, Some(&["x1", "x2", "x3"])).unwrap();
        assert_eq!(dt.nrows, 4);
        assert_eq!(dt.ncols, 3);
        let ms = dt.missing_summary();
        assert_eq!(ms.total_missing, 2);
        assert_eq!(ms.complete_rows, 2);
        let (mat, dropped) = dt.to_matrix_listwise().unwrap();
        assert_eq!(dropped, 2);
        assert_eq!(mat.nrows, 2);
        assert_eq!(mat.get(0, 0), 10.5);
        assert_eq!(mat.get(1, 2), 1.0);
    }

    #[test]
    fn test_json_ingest_with_nulls() {
        let js = r#"{"headers": ["a", "b"], "data": [[1.0, 2.5], [null, 4.0], [3.0, 5.0]]}"#;
        let dt = DataTable::from_json_str(js).unwrap();
        assert_eq!(dt.headers, vec!["a", "b"]);
        assert_eq!(dt.nrows, 3);
        let (mat, dropped) = dt.to_matrix_listwise().unwrap();
        assert_eq!(dropped, 1);
        assert_eq!(mat.nrows, 2);
    }
}
