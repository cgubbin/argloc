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
    NonFiniteDerivative,
    NonFiniteLogDerivative,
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

#[derive(Clone, Copy, Debug)]
struct Domain {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}
impl Domain {
    fn root() -> Self {
        Self {
            x0: -1.0,
            x1: 1.0,
            y0: -1.0,
            y1: 1.0,
        }
    }
    fn corners(self) -> [C; 4] {
        [
            C::new(self.x0, self.y0),
            C::new(self.x1, self.y0),
            C::new(self.x1, self.y1),
            C::new(self.x0, self.y1),
        ]
    }
    fn children(self) -> [Self; 4] {
        let x = (self.x0 + self.x1) * 0.5;
        let y = (self.y0 + self.y1) * 0.5;
        [
            Self {
                x0: self.x0,
                x1: x,
                y0: self.y0,
                y1: y,
            },
            Self {
                x0: x,
                x1: self.x1,
                y0: self.y0,
                y1: y,
            },
            Self {
                x0: x,
                x1: self.x1,
                y0: y,
                y1: self.y1,
            },
            Self {
                x0: self.x0,
                x1: x,
                y0: y,
                y1: self.y1,
            },
        ]
    }
    fn truth(self, poles: &[C]) -> Option<usize> {
        if poles.iter().any(|p| {
            p.re >= self.x0
                && p.re <= self.x1
                && p.im >= self.y0
                && p.im <= self.y1
                && (p.re == self.x0 || p.re == self.x1 || p.im == self.y0 || p.im == self.y1)
        }) {
            return None;
        }
        Some(
            poles
                .iter()
                .filter(|p| p.re > self.x0 && p.re < self.x1 && p.im > self.y0 && p.im < self.y1)
                .count(),
        )
    }
}
#[derive(Clone)]
enum Denominator {
    Product(Vec<C>),
    Ring { n: u32, r: f64, angle: f64 },
}
struct Fixture {
    name: String,
    denominator: Denominator,
    poles: Vec<C>,
    k: f64,
    scale: f64,
}
impl Fixture {
    fn product(name: String, poles: Vec<C>, k: f64) -> Self {
        let scale = 4.0f64.powi(poles.len() as i32);
        Self {
            name,
            denominator: Denominator::Product(poles.clone()),
            poles,
            k,
            scale,
        }
    }
    fn ring(n: u32) -> Self {
        let r = 0.3;
        let angle = 0.173;
        let poles = (0..n)
            .map(|j| C::from_polar(r, (angle + TAU * j as f64) / n as f64))
            .collect();
        Self {
            name: format!("ring_{n}_simple_poles"),
            denominator: Denominator::Ring { n, r, angle },
            poles,
            k: 0.0,
            scale: 2.0f64.powf(n as f64 / 2.0),
        }
    }
    fn denominator(&self, z: C) -> C {
        match &self.denominator {
            Denominator::Product(ps) => ps.iter().map(|p| z - p).product(),
            Denominator::Ring { n, r, angle } => {
                z.powu(*n) - C::from_polar(r.powi(*n as i32), *angle)
            }
        }
    }
    fn raw_value(&self, z: C) -> C {
        self.scale * (C::new(0.0, self.k) * (z - C::new(0.0, 1.0))).exp() / self.denominator(z)
    }
    fn log_derivative(&self, z: C) -> C {
        C::new(0.0, self.k)
            - match &self.denominator {
                Denominator::Product(ps) => {
                    ps.iter().map(|p| C::new(1.0, 0.0) / (z - p)).sum::<C>()
                }
                Denominator::Ring { n, .. } => *n as f64 * z.powu(*n - 1) / self.denominator(z),
            }
    }
}
struct Model<'a> {
    fixture: &'a Fixture,
    stats: &'a Stats,
}
impl ComplexFunction for Model<'_> {
    type Complex = C;
    type Error = Error;
    fn bundle(&self, z: C) -> Result<FunctionBundle<C>, Error> {
        self.stats.values.set(self.stats.values.get() + 1);
        self.stats.derivatives.set(self.stats.derivatives.get() + 1);
        let f = self.fixture.raw_value(z);
        Ok(FunctionBundle::new(f, f * self.fixture.log_derivative(z)))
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
        Ok(self.0.fixture.raw_value(z))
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
        let v = *b.value();
        let d = *b.derivative();
        if !v.re.is_finite() || !v.im.is_finite() {
            return Err(Error::NonFinite);
        }
        if !d.re.is_finite() || !d.im.is_finite() {
            return Err(Error::NonFiniteDerivative);
        }
        if v.norm() <= 1e-12 {
            return Err(Error::NearZero);
        }
        let ratio = d / v;
        if !ratio.re.is_finite() || !ratio.im.is_finite() {
            return Err(Error::NonFiniteLogDerivative);
        }
        Ok(ratio)
    }
}
fn integer(x: f64) -> Result<isize, Error> {
    if (x - x.round()).abs() > 1e-6 {
        Err(Error::NonInteger)
    } else {
        Ok(x.round() as isize)
    }
}
fn quadrature(p: &Provider<'_>, domain: Domain) -> Result<isize, String> {
    let mut points = domain.corners().to_vec();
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
    domain: Domain,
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
        let c = self.domain.corners();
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
fn phase(p: &Provider<'_>, domain: Domain, initial_depth: u32) -> Result<isize, String> {
    let mut engine = Phase {
        p,
        domain,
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

#[derive(Clone, Copy, Debug)]
enum Method {
    Full,
    Consistency,
    PeriodicAudit,
    VerifiedNonempty,
}
#[derive(Default)]
struct Work {
    quad_calls: usize,
    phase_calls: usize,
    accepted: usize,
    fallbacks: usize,
    audits: usize,
    reference_mismatches: usize,
    phase_errors: Vec<String>,
    consistency_rejections: usize,
}
#[derive(Debug)]
struct Leaf {
    domain: Domain,
    count: usize,
}
struct Search<'a> {
    p: &'a Provider<'a>,
    method: Method,
    initial_depth: u32,
    work: Work,
    leaves: Vec<Leaf>,
    inject_next: bool,
    trace: bool,
    truth_poles: &'a [C],
}
impl Search<'_> {
    fn q(&mut self, d: Domain) -> Result<usize, String> {
        self.work.quad_calls += 1;
        let w = quadrature(self.p, d)?;
        if w > 0 {
            return Err("OppositeSignCount".into());
        }
        Ok((-w) as usize)
    }
    fn split(&mut self, d: Domain, parent: usize, remaining: usize) -> Result<(), String> {
        if remaining == 0 || parent == 0 {
            self.leaves.push(Leaf {
                domain: d,
                count: parent,
            });
            return Ok(());
        }
        let children = d.children();
        let mut measured: [Option<usize>; 4] = [None; 4];
        let proposal = if matches!(self.method, Method::Full) {
            None
        } else {
            let mut raw = Vec::new();
            for child in children {
                self.work.phase_calls += 1;
                match phase(self.p, child, self.initial_depth) {
                    Ok(w) => raw.push(-w),
                    Err(error) => {
                        self.work.phase_errors.push(error);
                        raw.clear();
                        break;
                    }
                }
            }
            if self.inject_next {
                // Controlled corrupted proposal: conservation holds but location is wrong.
                self.inject_next = false;
                raw = vec![parent as isize, 0, 0, 0];
            }
            if raw.len() == 4
                && raw.iter().all(|&n| n >= 0)
                && raw.iter().sum::<isize>() == parent as isize
            {
                Some(raw.into_iter().map(|n| n as usize).collect::<Vec<_>>())
            } else {
                if raw.len() == 4 {
                    self.work.consistency_rejections += 1;
                }
                None
            }
        };
        let mut accepted = false;
        if let Some(proposed) = &proposal {
            if self.trace {
                eprintln!(
                    "TRACE domain={d:?} parent={parent} proposed={proposed:?} truth={:?}",
                    children.map(|c| c.truth(self.truth_poles))
                );
            }

            self.work.accepted += 1;
            let audit_all = matches!(self.method, Method::PeriodicAudit)
                && self.work.accepted.is_multiple_of(4);
            if matches!(self.method, Method::VerifiedNonempty) || audit_all {
                let mut agrees = true;
                for j in 0..4 {
                    if proposed[j] > 0 || audit_all {
                        self.work.audits += 1;
                        let n = self.q(children[j])?;
                        measured[j] = Some(n);
                        if n != proposed[j] {
                            agrees = false;
                            self.work.reference_mismatches += 1;
                        }
                    }
                }
                accepted = agrees;
            } else {
                accepted = true;
            }
        }
        let counts = if accepted {
            proposal.unwrap()
        } else {
            if !matches!(self.method, Method::Full) {
                self.work.fallbacks += 1;
            }
            let mut values = Vec::new();
            for j in 0..4 {
                values.push(match measured[j] {
                    Some(n) => n,
                    None => self.q(children[j])?,
                });
            }
            if values.iter().sum::<usize>() != parent {
                return Err("ReferenceConservationFailure".into());
            }
            values
        };
        for j in 0..4 {
            self.split(children[j], counts[j], remaining - 1)?;
        }
        Ok(())
    }
}
fn main() {
    let c = |x, y| C::new(x, y);
    let mut fixtures = vec![
        Fixture::product("empty".into(), vec![], 0.0),
        Fixture::product("single".into(), vec![c(0.23, 0.17)], 0.0),
        Fixture::product(
            "two_same_quadrant".into(),
            vec![c(0.23, 0.17), c(0.31, 0.13)],
            0.0,
        ),
        Fixture::product(
            "two_opposite".into(),
            vec![c(0.23, 0.17), c(-0.31, -0.13)],
            0.0,
        ),
        Fixture::product(
            "four_quadrants".into(),
            vec![
                c(0.23, 0.17),
                c(-0.31, 0.13),
                c(-0.21, -0.19),
                c(0.29, -0.33),
            ],
            0.0,
        ),
        Fixture::product(
            "dense_16".into(),
            [-0.75, -0.25, 0.25, 0.75]
                .into_iter()
                .flat_map(|x| [-0.75, -0.25, 0.25, 0.75].into_iter().map(move |y| c(x, y)))
                .collect(),
            0.0,
        ),
        Fixture::product("boundary_collision".into(), vec![c(0.0, 0.0)], 0.0),
    ];
    fixtures.push(Fixture::product(
        "injected_consistent_redistribution".into(),
        vec![c(0.23, 0.17)],
        0.0,
    ));
    fixtures.push(Fixture::product(
        "natural_consistent_redistribution".into(),
        vec![c(0.21, 0.001), c(0.27, 0.002)],
        8.0 * std::f64::consts::PI,
    ));
    let mut safe_ring = Fixture::ring(256);
    safe_ring.name = "ring_256_moderate_range".into();
    safe_ring.denominator = Denominator::Ring {
        n: 256,
        r: 0.6,
        angle: 0.173,
    };
    safe_ring.poles = (0..256)
        .map(|j| C::from_polar(0.6, (0.173 + TAU * j as f64) / 256.0))
        .collect();
    fixtures.push(safe_ring);
    for d in [1e-3, 1e-6, 1e-9] {
        fixtures.push(Fixture::product(
            format!("near_split_{d:e}"),
            vec![c(d, 0.23)],
            0.0,
        ));
        fixtures.push(Fixture::product(
            format!("near_corner_{d:e}"),
            vec![c(d, d)],
            0.0,
        ));
        fixtures.push(Fixture::product(
            format!("close_pair_{d:e}"),
            vec![c(d, 0.23), c(-d, 0.23)],
            0.0,
        ));
    }
    for k in [4.0, 8.0, 12.0, 16.0, 30.0] {
        let k = k * std::f64::consts::PI;
        for d in [1e-3, 1e-6] {
            fixtures.push(Fixture::product(
                format!("prefactor_horizontal_single_{k:.3}_{d:e}"),
                vec![c(0.23, d)],
                k,
            ));
            fixtures.push(Fixture::product(
                format!("prefactor_horizontal_pair_{k:.3}_{d:e}"),
                vec![c(0.21, d), c(0.27, 2.0 * d)],
                k,
            ));
            fixtures.push(Fixture::product(
                format!("prefactor_cluster8_{k:.3}_{d:e}"),
                (0..8)
                    .map(|j| c(0.2 + 0.012 * j as f64, d * (1.0 + 0.3 * j as f64)))
                    .collect(),
                k,
            ));
        }
    }
    for n in [8, 16, 64, 256] {
        fixtures.push(Fixture::ring(n));
    }
    for k in [2.0, 8.0, 16.0, 30.0] {
        let k = k * std::f64::consts::PI;
        fixtures.push(Fixture::product(
            format!("prefactor_single_{k:.3}"),
            vec![c(0.23, 0.17)],
            k,
        ));
        fixtures.push(Fixture::product(
            format!("prefactor_pair_{k:.3}"),
            vec![c(1e-3, 0.23), c(-1e-3, 0.23)],
            k,
        ));
    }
    if let Ok(name) = std::env::var("ARGLOC_STUDY_TRACE_CASE") {
        fixtures.retain(|f| f.name == name);
    }
    if std::env::var_os("ARGLOC_STUDY_DIAGNOSTIC").is_some() {
        let f = Fixture::ring(256);
        for y in [-0.38, -0.3581208742694397, -0.35, -0.3, -0.2] {
            let z = C::new(0.0, y);
            let value = f.raw_value(z);
            let derivative = value * f.log_derivative(z);
            let direct = derivative / value;
            println!(
                "DIAGNOSTIC z={z:?} abs_f={:e} finite_inputs={} direct={direct:?} analytic={:?}",
                value.norm(),
                value.re.is_finite()
                    && value.im.is_finite()
                    && derivative.re.is_finite()
                    && derivative.im.is_finite(),
                f.log_derivative(z)
            );
        }
        return;
    }
    for fixture in &fixtures {
        for cheap in [false, true] {
            for (method, depth) in [
                (Method::Full, 0),
                (Method::Consistency, 0),
                (Method::Consistency, 3),
                (Method::PeriodicAudit, 0),
                (Method::PeriodicAudit, 3),
                (Method::VerifiedNonempty, 0),
                (Method::VerifiedNonempty, 3),
            ] {
                let mut times = Vec::new();
                let (mut values, mut derivatives) = (0, 0);
                let mut last_work = Work::default();
                let mut last_error = None;
                let (mut wrong, mut undefined) = (0, 0);
                let mut last_leaves = 0;
                for repeat in 0..3 {
                    let stats = Stats::default();
                    let base = Model {
                        fixture,
                        stats: &stats,
                    };
                    let provider: Box<Provider<'_>> = if cheap {
                        Box::new(ValueOnly(base))
                    } else {
                        Box::new(base)
                    };
                    let time = Instant::now();
                    let mut search = Search {
                        p: provider.as_ref(),
                        method,
                        initial_depth: depth,
                        work: Work::default(),
                        leaves: Vec::new(),
                        inject_next: fixture.name == "injected_consistent_redistribution",
                        trace: repeat == 0
                            && cheap
                            && depth == 0
                            && matches!(method, Method::VerifiedNonempty)
                            && std::env::var_os("ARGLOC_STUDY_TRACE_CASE").is_some(),
                        truth_poles: &fixture.poles,
                    };
                    let result = search.q(Domain::root()).and_then(|parent| {
                        search.split(
                            Domain::root(),
                            parent,
                            if matches!(
                                fixture.name.as_str(),
                                "injected_consistent_redistribution"
                                    | "natural_consistent_redistribution"
                            ) {
                                1
                            } else {
                                2
                            },
                        )
                    });
                    last_error = result.err();
                    wrong = 0;
                    undefined = 0;
                    if last_error.is_none() {
                        for leaf in &search.leaves {
                            match leaf.domain.truth(&fixture.poles) {
                                Some(n) => {
                                    if n != leaf.count {
                                        wrong += 1
                                    }
                                }
                                None => undefined += 1,
                            }
                        }
                    }
                    last_leaves = search.leaves.len();
                    last_work = search.work;
                    times.push(time.elapsed().as_nanos());
                    values = stats.values.get();
                    derivatives = stats.derivatives.get();
                }
                times.sort();
                let w = &last_work;
                println!(
                    "{{\"case\":{:?},\"method\":{:?},\"initial_panels_per_edge\":{},\"cheap_value_override\":{},\"fault_injected\":{},\"simple_poles\":{},\"prefactor_k\":{},\"wrong_leaves\":{},\"undefined_leaves\":{},\"leaves\":{},\"error\":{},\"quad_calls\":{},\"phase_calls\":{},\"fallbacks\":{},\"audits\":{},\"reference_mismatches\":{},\"phase_errors\":{:?},\"consistency_rejections\":{},\"value_work\":{},\"derivative_work\":{},\"median_ns\":{}}}",
                    fixture.name,
                    format!("{method:?}"),
                    if matches!(method, Method::Full) {
                        0
                    } else {
                        1 << depth
                    },
                    cheap,
                    fixture.name == "injected_consistent_redistribution",
                    fixture.poles.len(),
                    fixture.k,
                    wrong,
                    undefined,
                    last_leaves,
                    last_error
                        .as_ref()
                        .map(|e| format!("{e:?}"))
                        .unwrap_or("null".into()),
                    w.quad_calls,
                    w.phase_calls,
                    w.fallbacks,
                    w.audits,
                    w.reference_mismatches,
                    w.phase_errors,
                    w.consistency_rejections,
                    values,
                    derivatives,
                    times[1]
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn execute(
        f: &Fixture,
        method: Method,
        depth: usize,
        inject: bool,
    ) -> Result<(Vec<Leaf>, Work), String> {
        let stats = Stats::default();
        let model = Model {
            fixture: f,
            stats: &stats,
        };
        let mut search = Search {
            p: &model,
            method,
            initial_depth: 0,
            work: Work::default(),
            leaves: Vec::new(),
            inject_next: inject,
            trace: false,
            truth_poles: &f.poles,
        };
        let count = search.q(Domain::root())?;
        search.split(Domain::root(), count, depth)?;
        Ok((search.leaves, search.work))
    }
    fn correct(leaves: &[Leaf], f: &Fixture) -> bool {
        leaves
            .iter()
            .all(|l| l.domain.truth(&f.poles) == Some(l.count))
    }
    #[test]
    fn sparse_verification_saves_quadratures_without_wrong_empty_pruning() {
        let f = Fixture::product("single".into(), vec![C::new(0.23, 0.17)], 0.0);
        let (baseline, b) = execute(&f, Method::Full, 2, false).unwrap();
        let (hybrid, h) = execute(&f, Method::VerifiedNonempty, 2, false).unwrap();
        assert!(correct(&baseline, &f) && correct(&hybrid, &f));
        assert_eq!(b.quad_calls, 9);
        assert_eq!(h.quad_calls, 3);
    }
    #[test]
    fn natural_conserved_wrong_proposals_require_immediate_verification() {
        let f = Fixture::product(
            "natural".into(),
            vec![C::new(0.21, 0.001), C::new(0.27, 0.002)],
            8.0 * std::f64::consts::PI,
        );
        let (weak, _) = execute(&f, Method::Consistency, 1, false).unwrap();
        assert!(!correct(&weak, &f));
        let (periodic, _) = execute(&f, Method::PeriodicAudit, 1, false).unwrap();
        assert!(!correct(&periodic, &f));
        let (verified, w) = execute(&f, Method::VerifiedNonempty, 1, false).unwrap();
        assert!(correct(&verified, &f));
        assert_eq!(w.reference_mismatches, 2);
        assert_eq!(w.quad_calls, 5);
    }
    #[test]
    fn injected_consistent_redistribution_is_repaired_without_duplicate_audits() {
        let f = Fixture::product("injected".into(), vec![C::new(0.23, 0.17)], 0.0);
        let (verified, w) = execute(&f, Method::VerifiedNonempty, 1, true).unwrap();
        assert!(correct(&verified, &f));
        assert_eq!(w.reference_mismatches, 1);
        assert_eq!(w.quad_calls, 5);
    }
    #[test]
    fn boundary_collision_remains_an_explicit_failure() {
        let f = Fixture::product("boundary".into(), vec![C::new(0.0, 0.0)], 0.0);
        assert!(execute(&f, Method::Full, 2, false).is_err());
        assert!(execute(&f, Method::VerifiedNonempty, 2, false).is_err());
    }
    #[test]
    fn zero_pole_cancellation_cannot_establish_pole_only_emptiness() {
        struct Mixed;
        impl ComplexFunction for Mixed {
            type Complex = C;
            type Error = Error;
            fn bundle(&self, z: C) -> Result<FunctionBundle<C>, Error> {
                let a = C::new(0.2, 0.1);
                let b = C::new(-0.3, -0.2);
                Ok(FunctionBundle::new(
                    (z - a) / (z - b),
                    (a - b) / (z - b).powu(2),
                ))
            }
        }
        // Net winding is zero despite one pole: outside the hybrid's pole-only contract.
        assert_eq!(quadrature(&Mixed, Domain::root()).unwrap(), 0);
    }
}
