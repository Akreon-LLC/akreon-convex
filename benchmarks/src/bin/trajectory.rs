// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0

//! Native Clarabel trajectory timing with fixed sparsity.
use clarabel::{algebra::CscMatrix, solver::*};
use serde_json::Value;
use std::{io, time::Instant};

type Probe = unsafe extern "C" fn(*mut usize);

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let cold = args[2] == "cold";
    let probe: Option<Probe> = if args[3] == "heap" {
        // The replay library exports this signature and holds the pointer
        // only while the calling thread's counters are alive.
        unsafe {
            let symbol = libc::dlsym(libc::RTLD_DEFAULT, c"convex_heap_probe".as_ptr());
            assert!(!symbol.is_null());
            Some(std::mem::transmute::<*mut libc::c_void, Probe>(symbol))
        }
    } else {
        None
    };
    if let Some(f) = probe {
        let mut control = [0usize; 2];
        unsafe {
            f(control.as_mut_ptr());
            let allocation = std::hint::black_box(libc::malloc(1));
            f(std::ptr::null_mut());
            if allocation.is_null() || control[0] == 0 {
                panic!("heap probe is not interposed");
            }
            libc::free(allocation);
        }
    }
    let mut data: Value = serde_json::from_reader(io::stdin()).unwrap();
    let matrix = |v| CscMatrix::from(&serde_json::from_value::<Vec<Vec<f64>>>(v).unwrap());
    let p = matrix(data["P"].take());
    let mut a = matrix(data["A"].take());
    let bounds = data["bounds"].as_u64().unwrap() as usize;
    let mut cones = vec![NonnegativeConeT(bounds)];
    if a.m > bounds {
        cones.push(SecondOrderConeT(a.m - bounds));
    }
    let indices: Vec<_> = a
        .rowval
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r == bounds - 1).then_some(i))
        .collect();
    let settings = DefaultSettings {
        verbose: false,
        presolve_enable: false,
        max_iter: 100,
        max_threads: 1,
        direct_solve_method: "qdldl".into(),
        tol_gap_abs: 1e-7,
        tol_gap_rel: 1e-7,
        tol_feas: 1e-7,
        ..Default::default()
    };
    let mut cached: Option<DefaultSolver<f64>> = None;
    for tick in data["ticks"].as_array_mut().unwrap() {
        let (q, b, row): (Vec<f64>, Vec<f64>, Vec<f64>) =
            serde_json::from_value(tick.take()).unwrap();
        if !row.is_empty() {
            assert_eq!(indices.len(), row.len());
            for (&i, &v) in indices.iter().zip(&row) {
                a.nzval[i] = v;
            }
        }
        let mut heap = [0usize; 2];
        if let Some(f) = probe {
            unsafe { f(heap.as_mut_ptr()) }
        }
        let start = Instant::now();
        let solver = if let Some(s) = cached.as_mut() {
            s.update_q(&q).unwrap();
            s.update_b(&b).unwrap();
            if !row.is_empty() {
                s.update_A(&indices.iter().zip(row.iter())).unwrap();
            }
            s
        } else {
            cached.insert(DefaultSolver::new(&p, &q, &a, &b, &cones, settings.clone()).unwrap())
        };
        solver.solve();
        let ns = start.elapsed().as_nanos();
        if let Some(f) = probe {
            unsafe { f(std::ptr::null_mut()) }
        }
        let s = &solver.solution;
        print!(
            "{} {} {} 0 {} {}",
            ns,
            s.iterations,
            (s.status == SolverStatus::Solved) as u8,
            heap[0],
            heap[1]
        );
        for v in s.x.iter().chain(&s.z) {
            print!(" {v}");
        }
        println!();
        if cold {
            cached = None;
        }
    }
}
