// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0

//! Time native cold solves. Parsing, CSC conversion and validation are untimed.
use clarabel::{algebra::CscMatrix, solver::*};
use serde_json::{json, Value};
use std::{hint::black_box, io, time::Instant};

/// Calibrate independently, discarding calibration calls and the status probe.
fn measure(mut result: Value, samples: usize, mut solve: impl FnMut()) -> Value {
    let mut batch = 1usize;
    let mut times = Vec::new();
    let elapsed = |n, solve: &mut dyn FnMut()| {
        let start = Instant::now();
        for _ in 0..n {
            solve();
        }
        start.elapsed().as_nanos() as f64
    };
    if samples == 0 {
        let mut counters = [0usize; 2];
        // The replay library exports this exact signature. The same-thread
        // counter pointer stays valid until the probe is explicitly disarmed.
        unsafe {
            let symbol = libc::dlsym(libc::RTLD_DEFAULT, c"convex_heap_probe".as_ptr());
            assert!(!symbol.is_null());
            let probe: unsafe extern "C" fn(*mut usize) = std::mem::transmute(symbol);
            probe(counters.as_mut_ptr());
            solve();
            probe(std::ptr::null_mut());
        }
        result["allocations"] = json!(counters[0]);
        result["bytes"] = json!(counters[1]);
    } else if result["status"] == "Solved" {
        while batch < 1 << 20 && elapsed(batch, &mut solve) < 50000.0 {
            batch *= 2;
        }
        for _ in 0..samples {
            times.push(elapsed(batch, &mut solve) / batch as f64);
        }
    }
    result["batch"] = json!(batch);
    result["times"] = json!(times);
    result
}

/// Input is upper-triangular P and Ax + s = b in Clarabel cone order.
fn run(data: Value) -> Value {
    let q: Vec<f64> = serde_json::from_value(data["q"].clone()).unwrap();
    let b: Vec<f64> = serde_json::from_value(data["b"].clone()).unwrap();
    let a: Vec<Vec<f64>> = serde_json::from_value(data["A"].clone()).unwrap();
    let p: Vec<Vec<f64>> = serde_json::from_value(data["P"].clone()).unwrap();
    let blocks: Vec<(String, usize)> = serde_json::from_value(data["cones"].clone()).unwrap();
    let tol = data["tol"].as_f64().unwrap();
    let samples = data["samples"].as_u64().unwrap() as usize;
    let a = CscMatrix::from(&a);
    let p = CscMatrix::from(&p);
    let cones: Vec<_> = blocks
        .into_iter()
        .map(|(kind, n)| match kind.as_str() {
            "zero" => ZeroConeT(n),
            "nonnegative" => NonnegativeConeT(n),
            "soc" => SecondOrderConeT(n),
            "psd" => PSDTriangleConeT(n),
            _ => panic!("unsupported cone {kind}"),
        })
        .collect();
    let settings = DefaultSettings {
        verbose: false,
        max_iter: 100,
        max_threads: 1,
        direct_solve_method: "qdldl".into(),
        tol_gap_abs: tol,
        tol_gap_rel: tol,
        tol_feas: tol,
        ..Default::default()
    };
    let solve = || {
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings.clone()).unwrap();
        solver.solve();
        (solver.solution, solver.info.linsolver)
    };
    let (s, linear) = solve();
    // Print Clarabel's native timers before the final JSON line. Keep the
    // convergence callback on a separate replay outside all phase timings.
    if data["diagnose"] == true {
        use std::sync::{Arc, Mutex};
        let fresh = || DefaultSolver::new(&p, &q, &a, &b, &cones, settings.clone()).unwrap();
        let mut probe = fresh();
        probe.solve();
        probe.timers.as_ref().unwrap().print();
        let trace = Arc::new(Mutex::new(Vec::with_capacity(101)));
        let sink = trace.clone();
        let start = Instant::now();
        let mut replay = fresh();
        replay.set_termination_callback(move |info| {
            sink.lock().unwrap().push([
                info.iterations as f64,
                start.elapsed().as_nanos() as f64,
                info.res_primal,
                info.res_dual,
                info.mu,
                info.step_length,
                info.sigma,
                info.gap_abs,
            ]);
            false
        });
        replay.solve();
        for check in [&probe.solution, &replay.solution] {
            assert_eq!(check.status, s.status);
            assert_eq!(check.iterations, s.iterations);
            if s.status == SolverStatus::Solved {
                assert_eq!(check.x, s.x);
                assert_eq!(check.z, s.z);
            }
        }
        println!("{}", json!(*trace.lock().unwrap()));
    }
    assert_eq!(linear.threads, 1);
    assert_eq!(linear.name, "qdldl");
    let result = json!({"backend":linear.name,"threads":linear.threads,"status":format!("{:?}",s.status),"iterations":s.iterations,"x":s.x,"y":s.z});
    measure(result, samples, || {
        black_box(solve());
    })
}

#[cfg(target_os = "linux")]
#[link(name = "openblas")]
extern "C" {
    fn openblas_get_num_threads() -> libc::c_int;
}

fn main() {
    #[cfg(target_os = "linux")]
    unsafe {
        assert_eq!(openblas_get_num_threads(), 1);
    }
    let data = serde_json::from_reader(io::stdin()).unwrap();
    println!("{}", run(data));
}
