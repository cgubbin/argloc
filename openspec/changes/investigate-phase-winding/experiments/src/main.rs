//! Research comparison; sampled phase estimates are explicitly NOT certified.
use argloc::{ComplexFunction, FunctionBundle};
use num_complex::Complex64 as C;
use quad_rs::{Contour, FallibleIntegrable, IntegratorConfig, integrate_complex_fallible};
use std::{cell::Cell, collections::HashMap, time::Instant};
const TAU: f64 = std::f64::consts::TAU;
#[derive(Clone, Debug)]
enum Error {
    NearZero,
    NonFinite,
    Budget,
    Unresolved,
    NonInteger,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
#[derive(Default)]
struct Stats {
    values: Cell<usize>,
    derivatives: Cell<usize>,
}
#[derive(Clone, Copy)]
enum Kind {
    Root(C),
    Power(u32),
    Rational,
}
struct Model<'a> {
    kind: Kind,
    scale: f64,
    stats: &'a Stats,
}
impl Model<'_> {
    fn raw_value(&self, z: C) -> C {
        self.scale
            * match self.kind {
                Kind::Root(r) => z - r,
                Kind::Power(n) => z.powu(n),
                Kind::Rational => (z - 0.2) / (z + 0.4),
            }
    }
    fn raw_derivative(&self, z: C) -> C {
        self.scale
            * match self.kind {
                Kind::Root(_) => C::new(1.0, 0.0),
                Kind::Power(n) => n as f64 * z.powu(n - 1),
                Kind::Rational => C::new(0.6, 0.0) / (z + 0.4).powu(2),
            }
    }
}
impl ComplexFunction for Model<'_> {
    type Complex = C;
    type Error = Error;
    fn bundle(&self, z: C) -> Result<FunctionBundle<C>, Error> {
        self.stats.values.set(self.stats.values.get() + 1);
        self.stats.derivatives.set(self.stats.derivatives.get() + 1);
        Ok(FunctionBundle::new(
            self.raw_value(z),
            self.raw_derivative(z),
        ))
    }
}
struct ValueOnly<'a>(Model<'a>);
impl ComplexFunction for ValueOnly<'_> {
    type Complex = C;
    type Error = Error;
    fn bundle(&self, z: C) -> Result<FunctionBundle<C>, Error> {
        self.0.bundle(z)
    }
    fn value(&self, z: C) -> Result<C, Error> {
        self.0.stats.values.set(self.0.stats.values.get() + 1);
        Ok(self.0.raw_value(z))
    }
}
type Provider<'a> = dyn ComplexFunction<Complex = C, Error = Error> + 'a;
fn checked(v: C) -> Result<C, Error> {
    if !v.re.is_finite() || !v.im.is_finite() {
        Err(Error::NonFinite)
    } else if v.norm() <= 1e-12 {
        Err(Error::NearZero)
    } else {
        Ok(v)
    }
}
struct Log<'a>(&'a Provider<'a>);
impl FallibleIntegrable for Log<'_> {
    type Float = f64;
    type Input = C;
    type Output = C;
    type Error = Error;
    fn fallible_integrand(&self, z: &C) -> Result<C, Error> {
        let b = self.0.bundle(*z)?;
        let v = checked(*b.value())?;
        let d = *b.derivative();
        if !d.re.is_finite() || !d.im.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(d / v)
    }
}
fn corners() -> [C; 4] {
    [
        C::new(-1.0, -1.0),
        C::new(1.0, -1.0),
        C::new(1.0, 1.0),
        C::new(-1.0, 1.0),
    ]
}
fn integer(x: f64) -> Result<isize, Error> {
    if (x - x.round()).abs() > 1e-6 {
        Err(Error::NonInteger)
    } else {
        Ok(x.round() as isize)
    }
}
fn quadrature(p: &Provider<'_>) -> Result<isize, String> {
    let mut points = corners().to_vec();
    points.push(points[0]);
    let config = IntegratorConfig::default()
        .with_absolute_tolerance(1e-8)
        .with_relative_tolerance(1e-8)
        .with_tolerance_window(2)
        .with_max_function_evalutions(50000);
    let r = integrate_complex_fallible(Log(p), Contour::piecewise_linear(points), config)
        .map_err(|e| format!("{e:?}"))?;
    if r.integral.re.abs() / TAU > 1e-6 {
        return Err("NonIntegerComplexResidual".into());
    }
    integer(r.integral.im / TAU).map_err(|e| format!("{e:?}"))
}
struct Phase<'a> {
    p: &'a Provider<'a>,
    cache: HashMap<(u64, u32), C>,
    requests: usize,
}
impl Phase<'_> {
    fn node(&mut self, mut j: u64, mut depth: u32) -> Result<C, Error> {
        if j == 4 * (1u64 << depth) {
            j = 0;
            depth = 0;
        }
        while depth > 0 && j.is_multiple_of(2) {
            j /= 2;
            depth -= 1;
        }
        if let Some(v) = self.cache.get(&(j, depth)) {
            return Ok(*v);
        }
        if self.requests >= 50000 {
            return Err(Error::Budget);
        }
        self.requests += 1;
        let denominator = 1u64 << depth;
        let edge = (j / denominator) as usize;
        let t = (j % denominator) as f64 / denominator as f64;
        let c = corners();
        let z = c[edge] * (1.0 - t) + c[(edge + 1) % 4] * t;
        let v = checked(self.p.value(z)?)?;
        self.cache.insert((j, depth), v);
        Ok(v)
    }
    fn delta(a: C, b: C) -> f64 {
        let d = b.arg() - a.arg();
        d.sin().atan2(d.cos())
    }
    fn interval(&mut self, j: u64, d: u32) -> Result<f64, Error> {
        let a = self.node(j, d)?;
        let b = self.node(j + 1, d)?;
        let m = self.node(2 * j + 1, d + 1)?;
        let left = Self::delta(a, m);
        let right = Self::delta(m, b);
        let coarse = Self::delta(a, b);
        if left.abs() <= std::f64::consts::FRAC_PI_4
            && right.abs() <= std::f64::consts::FRAC_PI_4
            && (left + right - coarse).abs() < std::f64::consts::PI
        {
            return Ok(left + right);
        }
        if d >= 42 {
            return Err(Error::Unresolved);
        }
        Ok(self.interval(2 * j, d + 1)? + self.interval(2 * j + 1, d + 1)?)
    }
}
fn phase(p: &Provider<'_>, initial_depth: u32) -> Result<isize, String> {
    let mut engine = Phase {
        p,
        cache: HashMap::new(),
        requests: 0,
    };
    let mut total = 0.0;
    for j in 0..4 * (1u64 << initial_depth) {
        total += engine
            .interval(j, initial_depth)
            .map_err(|e| format!("{e:?}"))?;
    }
    integer(total / TAU).map_err(|e| format!("{e:?}"))
}
fn main() {
    let mut cases = vec![
        (
            "interior".to_owned(),
            Kind::Root(C::new(0.2, 0.1)),
            1.0,
            Some(1),
        ),
        ("power8".into(), Kind::Power(8), 1.0, Some(8)),
        ("power64".into(), Kind::Power(64), 1.0, Some(64)),
        ("power256".into(), Kind::Power(256), 1.0, Some(256)),
        ("root_and_pole".into(), Kind::Rational, 1.0, Some(0)),
    ];
    for d in [1e-1, 1e-3, 1e-6, 1e-9, 1e-12, 0.0, -1e-6] {
        cases.push((
            format!("edge_distance_{d:e}"),
            Kind::Root(C::new(1.0 - d, 0.0)),
            1.0,
            if d == 0.0 {
                None
            } else {
                Some(if d > 0.0 { 1 } else { 0 })
            },
        ));
    }
    for scale in [1e-6, 1e6] {
        cases.push((
            format!("scale_{scale:e}"),
            Kind::Root(C::new(0.2, 0.1)),
            scale,
            Some(1),
        ));
    }
    for (name, kind, scale, expected) in cases {
        for cheap in [false, true] {
            for method in ["quad", "phase_midpoint_1", "phase_midpoint_8"] {
                let mut times = Vec::new();
                let mut result = Err(String::new());
                let (mut values, mut derivatives) = (0, 0);
                for _ in 0..5 {
                    let stats = Stats::default();
                    let base = Model {
                        kind,
                        scale,
                        stats: &stats,
                    };
                    let provider: Box<Provider<'_>> = if cheap {
                        Box::new(ValueOnly(base))
                    } else {
                        Box::new(base)
                    };
                    let time = Instant::now();
                    result = match method {
                        "quad" => quadrature(provider.as_ref()),
                        "phase_midpoint_1" => phase(provider.as_ref(), 0),
                        _ => phase(provider.as_ref(), 3),
                    };
                    times.push(time.elapsed().as_nanos());
                    values = stats.values.get();
                    derivatives = stats.derivatives.get();
                }
                times.sort();
                let count = result
                    .as_ref()
                    .map(|n| n.to_string())
                    .unwrap_or("null".into());
                let error = result.err();
                let expected_text = expected.map(|n| n.to_string()).unwrap_or("null".into());
                let correct = if let Ok(n) = count.parse::<isize>() {
                    Some(n) == expected
                } else {
                    false
                };
                println!(
                    "{{\"case\":{name:?},\"method\":{method:?},\"cheap_value_override\":{cheap},\"expected\":{expected_text},\"count\":{count},\"correct\":{correct},\"error\":{},\"value_work\":{values},\"derivative_work\":{derivatives},\"median_ns\":{},\"certified\":false}}",
                    error
                        .as_ref()
                        .map(|e| format!("{e:?}"))
                        .unwrap_or("null".into()),
                    times[2]
                );
            }
        }
    }
}
