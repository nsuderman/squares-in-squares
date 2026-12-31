use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::fs;
use std::io::Write;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct Square {
    pub x: f64,
    pub y: f64,
    pub angle: f64,
}

#[derive(Clone, Debug)]
pub struct Packing {
    pub n: usize,
    pub squares: Vec<Square>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SquareRecord {
    pub square_id: usize,
    pub x: String,
    pub y: String,
    pub angle: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct StoreRecord {
    pub n: usize,
    #[serde(rename = "L_str")]
    pub l_str: String,
    pub score: f64,
    pub source: String,
    #[serde(default)]
    pub updated_at: String,
    pub squares: Vec<SquareRecord>,
}

#[derive(Debug, Serialize)]
pub struct CandidateRecord {
    pub n: usize,
    #[serde(rename = "L_est")]
    pub l_est: f64,
    pub source: String,
    pub squares: Vec<SquareRecord>,
}

/// Normalize angle into (-pi/4, pi/4] exploiting 4-fold unit-square symmetry.
#[inline]
pub fn normalize_angle(a: f64) -> f64 {
    let mut r = (a + FRAC_PI_4).rem_euclid(FRAC_PI_2) - FRAC_PI_4;
    if r <= -FRAC_PI_4 {
        r += FRAC_PI_2;
    }
    r
}

impl Packing {
    /// Load a packing from solutions/best/n_XXXX.json.
    pub fn load_store_json(path: &Path) -> Result<(Self, f64), String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        let rec: StoreRecord = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {}", path.display(), e))?;
        let mut sqs = Vec::with_capacity(rec.squares.len());
        let mut ordered = rec.squares;
        ordered.sort_by_key(|s| s.square_id);
        for s in ordered {
            let x: f64 = s
                .x
                .parse()
                .map_err(|e| format!("bad x {:?}: {}", s.x, e))?;
            let y: f64 = s
                .y
                .parse()
                .map_err(|e| format!("bad y {:?}: {}", s.y, e))?;
            let angle: f64 = s
                .angle
                .parse()
                .map_err(|e| format!("bad angle {:?}: {}", s.angle, e))?;
            sqs.push(Square {
                x,
                y,
                angle: normalize_angle(angle),
            });
        }
        if sqs.len() != rec.n {
            return Err(format!("expected {} squares, got {}", rec.n, sqs.len()));
        }
        let l_est = rec
            .l_str
            .parse::<f64>()
            .unwrap_or_else(|_| crate::geom::measure_side_raw(&sqs));
        let mut p = Self { n: rec.n, squares: sqs };
        p.canonicalize();
        Ok((p, l_est))
    }

    pub fn load_from_store_dir(store_dir: &Path, n: usize) -> Result<(Self, f64), String> {
        let path = store_dir.join(format!("n_{:04}.json", n));
        Self::load_store_json(&path)
    }

    /// Shift packing so min_x == 0, min_y == 0 and normalize angles into (-pi/4, pi/4].
    pub fn canonicalize(&mut self) {
        if self.squares.is_empty() {
            return;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        for s in &mut self.squares {
            s.angle = normalize_angle(s.angle);
            let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
            if s.x - r < min_x {
                min_x = s.x - r;
            }
            if s.y - r < min_y {
                min_y = s.y - r;
            }
        }
        for s in &mut self.squares {
            s.x -= min_x;
            s.y -= min_y;
        }
    }

    /// Flatten into [x0, y0, theta0, x1, y1, theta1, ...].
    pub fn to_vec(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(self.n * 3);
        for s in &self.squares {
            v.push(s.x);
            v.push(s.y);
            v.push(s.angle);
        }
        v
    }

    /// Unflatten from [x0, y0, theta0, ...].
    pub fn from_vec(n: usize, v: &[f64]) -> Self {
        let mut squares = Vec::with_capacity(n);
        for i in 0..n {
            squares.push(Square {
                x: v[3 * i],
                y: v[3 * i + 1],
                angle: v[3 * i + 2],
            });
        }
        Self { n, squares }
    }

    pub fn to_square_records(&self) -> Vec<SquareRecord> {
        self.squares
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let a = if s.angle == 0.0 { 0.0 } else { s.angle };
                SquareRecord {
                    square_id: i,
                    x: format!("{}", s.x),
                    y: format!("{}", s.y),
                    angle: if a == 0.0 { "0".to_string() } else { format!("{}", a) },
                }
            })
            .collect()
    }

    pub fn to_candidate_record(&self, source: &str) -> CandidateRecord {
        let mut copy = self.clone();
        copy.canonicalize();
        let l_est = crate::geom::measure_side(&copy);
        CandidateRecord {
            n: copy.n,
            l_est,
            source: source.to_string(),
            squares: copy.to_square_records(),
        }
    }

    /// Emit candidate JSON record WITHOUT shifting or normalizing angles after certification.
    pub fn to_candidate_record_verbatim(&self, source: &str) -> CandidateRecord {
        let l_est = crate::geom::measure_side(self);
        CandidateRecord {
            n: self.n,
            l_est,
            source: source.to_string(),
            squares: self.to_square_records(),
        }
    }

    pub fn write_store_json(&self, path: &Path, source: &str) -> Result<f64, String> {
        let mut copy = self.clone();
        copy.canonicalize();
        let l_est = crate::geom::measure_side(&copy);
        let score = l_est / (copy.n as f64).sqrt() - 1.0;
        let rec = StoreRecord {
            n: copy.n,
            l_str: format!("{:.17}", l_est),
            score,
            source: source.to_string(),
            updated_at: String::new(),
            squares: copy.to_square_records(),
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {}", e))?;
        }
        let s = serde_json::to_string(&rec).map_err(|e| format!("serialize failed: {}", e))?;
        fs::write(path, s).map_err(|e| format!("write failed: {}", e))?;
        Ok(l_est)
    }
}

pub fn append_candidate_jsonl(path: &Path, cand: &CandidateRecord) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {}", e))?;
        }
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {} failed: {}", path.display(), e))?;
    let line = serde_json::to_string(cand).map_err(|e| format!("serialize failed: {}", e))?;
    writeln!(file, "{}", line).map_err(|e| format!("write failed: {}", e))?;
    Ok(())
}
