# fork-join-splat

This is a course project for NYU PPA (CSCI-GA.3033-121, Fall 2026): a parallel CPU renderer for 3D Gaussian splatting, written in C++17 with ParlayLib.
The full proposal is in `PPA_Project_Proposal.pdf`.

Deadlines: checkpoint on 2026-11-30, final on 2026-12-14. All measurements run on the Courant crunchy servers (32 cores, 64 threads).

Rules that come from the proposal:
- The sequential baseline is a separate single-threaded implementation using `std::sort`. It must not be the parallel code run on one thread.
- Output has to be deterministic. Blend in depth order, break ties by Gaussian id, and use a fixed opacity cutoff.
- The seq and par outputs must match within the checker's tolerance.

The current plan and progress are tracked in @milestones.md.
