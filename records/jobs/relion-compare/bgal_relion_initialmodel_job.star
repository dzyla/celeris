
# version 50001

data_job

_rlnJobTypeLabel             relion.initialmodel
_rlnJobIsContinue                       0
_rlnJobIsTomo                           0
 

# version 50001

data_joboptions_values

loop_ 
_rlnJobOptionVariable #1 
_rlnJobOptionValue #2 
ctf_intact_first_peak         No 
do_combine_thru_disc         No 
do_ctf_correction        Yes 
do_parallel_discio        Yes 
do_preread_images        Yes 
  do_queue         No 
 do_run_C1        Yes 
do_solvent        Yes 
   fn_cont         "" 
    fn_img particles.star 
   gpu_ids          0 
min_dedicated          1 
nr_classes          1 
   nr_iter        200 
    nr_mpi          1 
   nr_pool         30 
nr_threads          6 
other_args         "" 
particle_diameter        191 
      qsub     sbatch 
qsubscript /public/EM/RELION/relion/bin/relion_qsub.csh 
 queuename    openmpi 
scratch_dir         "" 
  sym_name         D2 
 tau_fudge          4 
   use_gpu        Yes 
 
