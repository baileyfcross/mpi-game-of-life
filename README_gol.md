# Conway's Game of Life with MPI and CUDA

## What this code does

This project runs Conway's Game of Life with MPI and CUDA.

Each MPI rank owns a block of rows from the full board. Each rank uses one GPU to update its local cells. Neighboring MPI ranks exchange halo rows so boundary cells can be updated correctly.

The code is set up for AiMOS and uses the POWER9 cycle counter for timing.

## Main files

### `life_mpi.c`
This file handles:
- MPI startup and shutdown
- command line arguments
- domain decomposition across MPI ranks
- halo row exchange between ranks
- timing with the POWER9 clock
- writing the final board to `lifeout.out`
- printing one CSV result row from rank 0

### `life_cuda.cu`
This file handles:
- GPU selection
- GPU memory allocation
- copying board data between host and device
- CUDA kernels for Game of Life updates
- interior and boundary update paths for overlap mode

### `Makefile.gol`
This builds the program and provides a `clean` target.

### `build_life.sh`
This loads the needed modules and builds the executable.

### `run_life.sh`
This is the SLURM batch script. It builds the code and runs the experiment sweep.

## How the program works

1. MPI starts and each rank gets a portion of the global board.
2. Each rank initializes its local cells.
3. Each rank copies its local board to the GPU.
4. For each generation:
   - boundary rows are copied from the GPU to the host
   - MPI exchanges halo rows with neighboring ranks
   - ghost rows are copied back to the GPU
   - the CUDA kernel updates the board
5. At the end, rank 0 prints one CSV row with timing and status.
6. The final board is written to `lifeout.out`.

## Command line arguments

The program supports these options:

- `-W <width>`: global board width
- `-H <height>`: global board height
- `-G <generations>`: number of generations
- `-i random|glider`: initial pattern
- `-s <seed>`: random seed
- `-t <threads_x>`: CUDA block size in x
- `-u <threads_y>`: CUDA block size in y
- `-p <0|1>`: periodic boundaries off or on
- `-o <0|1>`: overlap communication and computation off or on
- `-c <checkpoint_every>`: write intermediate checkpoints every N generations

## Important options

### Overlap
`-o 0` uses the simple path:
- exchange halo rows
- run the update kernel

`-o 1` uses the overlap path:
- compute interior rows first
- exchange halo rows while interior work is happening
- compute boundary rows after halo data arrives

This is used to test whether communication can be hidden behind computation.

### Checkpointing
`-c 0` means no intermediate checkpoints.

`-c N` means the program writes the board every N generations.

The final board is still written at the end of a successful run.

## Timing

Timing is done inside `life_mpi.c` with the POWER9 clock function:
- `getticks()` reads the POWER9 cycle counter
- elapsed cycles are converted to seconds using `512000000.0`

The timed region is the simulation loop, not the full build or job startup.

## Program output

### `lifeout.out`
This is the final board written as text.
- `O` means alive
- `.` means dead

### `life_results.csv`
This contains one row per run:

`width,height,generations,init_mode,overlap,checkpoint_every,ranks,seconds,status`

Example:

`512,512,100,random,0,0,4,0.013946,Success`

### `life_readable.log`
This contains readable run information and error output from the job.

## Build

Use:

```bash
make -f Makefile.gol
```

To clean build and output files:

```bash
make -f Makefile.gol clean
```

## Run on AiMOS

Submit the batch script with:

```bash
sbatch run_life.sh
```

## What `run_life.sh` does

`run_life.sh`:
1. loads AiMOS modules
2. runs `build_life.sh`
3. loops over selected grid sizes and generation counts
4. appends one CSV row per run into `life_results.csv`

## Typical test sweep

The script is currently set up to test:
- grid sizes: `128, 256, 512, 1024, 2048`
- generations: `10, 20, 50, 100, 200`

This gives multiple runs so you can compare how runtime changes with problem size.

## What to check if something goes wrong

1. Make sure the program builds with `make -f Makefile.gol`.
2. Make sure `life_results.csv` is getting one row per run.
3. Check `life_readable.log` for MPI or CUDA errors.
4. Run one small test manually before doing the full sweep.

Example manual test:

```bash
mpirun -np 4 ./life -W 128 -H 128 -G 10 -i random -o 0 -c 0
```

## Summary

This code is a hybrid MPI and CUDA implementation of Conway's Game of Life for AiMOS.

- MPI splits the board across ranks
- CUDA updates local cells on the GPU
- MPI exchanges halo rows between ranks
- POWER9 timing measures the simulation time
- the final results go to `life_results.csv`
- the final board goes to `lifeout.out`
