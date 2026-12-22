#ifndef ATMSIM_MULTIRATE_STEPPER_H
#define ATMSIM_MULTIRATE_STEPPER_H

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>
#include <AMReX_IntegratorBase.H>

#include <ATMSIM_Integrator_slow_headers.H>
#include <ATMSIM_Integrator_fast_headers.H>

#include <algorithm>
#include <functional>

template<class T>
class MultirateSplitIntegrator
{
private:
    std::function<void(T&, const T&,   const double, const double)> rhs;
    std::function<void(T&, T&, T&,     const double, const double, const double, const int)> slow_rhs_prep;
    std::function<void(T&, T&, T&, T&, const double, const double, const double, const int)> slow_rhs_post;
    std::function<void(int, int, int, T&, const T&, T&, T&, const double, const double,
                                                            const amrex::Real, const double,
                                                            const double)> acoustic_inner_step;

    double timestep = 0.0;

    int slow_fast_step_ratio = 0;

    int inner_stepping_off = -1;

    int basedensityweighted = -1;

    IntegratorKind stepping_scheme = IntegratorKind::RK2;

    int state_ncomp = -1;

    int force_stage1_single_cycle = -1;

    std::function<void (T&, T&, T&, const double, const double, int)> skip_inner_step_fun;


    amrex::Vector<std::unique_ptr<T> > owned_storage;
    T* state_sum = nullptr;
    T* slow_forcing = nullptr;

    void allocate_storage_like (const T& S_data)
    {
        const bool with_ghost_cells = true;
        owned_storage.clear();
        amrex::IntegratorOps<T>::CreateLike(owned_storage, S_data, with_ghost_cells);
        state_sum = owned_storage[0].get();
        amrex::IntegratorOps<T>::CreateLike(owned_storage, S_data, with_ghost_cells);
        slow_forcing = owned_storage[1].get();
        for (long idx = 0; idx < state_sum->size(); idx++) { (*state_sum)[idx].setVal(0); }
        for (long idx = 0; idx < slow_forcing->size(); idx++) { (*slow_forcing)[idx].setVal(0); }
    }

public:
    MultirateSplitIntegrator () = default;

    MultirateSplitIntegrator (const T& S_data)
    {
        allocate_storage_like(S_data);
    }

    void initialize (const T& S_data)
    {
        allocate_storage_like(S_data);
    }

    ~MultirateSplitIntegrator () = default;

    MultirateSplitIntegrator (MultirateSplitIntegrator&&)  noexcept = default;

    MultirateSplitIntegrator& operator= (MultirateSplitIntegrator&& other)  noexcept = default;


    MultirateSplitIntegrator (const MultirateSplitIntegrator& other) = delete;
    MultirateSplitIntegrator& operator= (const MultirateSplitIntegrator& other) = delete;

    void setConsCompCount (int _cons_comp_count)
    {
        state_ncomp = _cons_comp_count;
    }

    void setReducedCompr (int _reduced_compr)
    {
        basedensityweighted = _reduced_compr;
    }

    void setSteppingScheme (IntegratorKind _stepping_scheme = IntegratorKind::RK2)
    {
        stepping_scheme = _stepping_scheme;
    }

    void setInnerSteppingOff (int _inner_stepping_off)
    {
        inner_stepping_off = _inner_stepping_off;
    }

    void setFirstStageSingleInnerStep (int _first_stage_single_inner_step)
    {
        force_stage1_single_cycle = _first_stage_single_inner_step;
    }

    void set_slow_rhs_prep (std::function<void(T&, T&, T&, const double, const double, const double, const int)> F)
    {
        slow_rhs_prep = F;
    }
    void set_slow_rhs_post (std::function<void(T&, T&, T&, T&, const double, const double, const double, const int)> F)
    {
        slow_rhs_post = F;
    }

    void set_acoustic_inner_step (std::function<void(int, int, int, T&, const T&, T&, T&,
                                                      const double, const double,
                                                      const amrex::Real, const double,
                                                      const double)> F)
    {
        acoustic_inner_step = F;
    }

    void set_slow_fast_step_ratio (const int fast_per_slow = 1)
    {
        slow_fast_step_ratio = fast_per_slow;
    }

    int get_slow_fast_step_ratio ()
    {
        return slow_fast_step_ratio;
    }

    void set_skip_inner_step_fun (std::function<void (T&, T&, T&, const double, const double, int)> F)
    {
        skip_inner_step_fun = F;
    }

    std::function<void(T&, const T&, const double, const double)> get_tendency_operator ()
    {
        return rhs;
    }

    double advance (T& S_old, T& S_new, double time, const double time_step)
    {
    BL_PROFILE_REGION("MRI_advance");
        using namespace amrex;

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(inner_stepping_off >= 0 && basedensityweighted >= 0 &&
                                         force_stage1_single_cycle >= 0 && state_ncomp > 0,
            "MultirateSplitIntegrator::advance: setInnerSteppingOff, setReducedCompr, "
            "setFirstStageSingleInnerStep and setConsCompCount must be called before advance");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state_sum != nullptr && slow_forcing != nullptr,
            "MultirateSplitIntegrator::advance: integrator storage must be initialized before advance");

        timestep = time_step;

        const int inner_step_ratio = get_slow_fast_step_ratio();

        if (!inner_stepping_off) {
            AMREX_ALWAYS_ASSERT(inner_step_ratio > 1 && inner_step_ratio % 2 == 0);
        }



        int num_state_types = InteriorVarIds::NumTypes;

        Vector<int> num_var_names = {state_ncomp, 1, 1, 1};
        for (int i(0); i<num_state_types; ++i)
        {
            MultiFab::Copy(S_new[i],S_old[i],0,0,num_var_names[i],S_old[i].nGrowVect());
        }

        double fast_timestep;

        int nsubsteps;


        double stage_eval_time = time;
        double prior_time_stage;

        if (!basedensityweighted) {
          for (int nrk = 0; nrk < 3; nrk++)
          {
            prior_time_stage = stage_eval_time;

            if (nrk == 0) {
                if (force_stage1_single_cycle || inner_stepping_off) {
                    nsubsteps = 1;
                    fast_timestep      = timestep / three;
                } else {
                    nsubsteps = std::max(inner_step_ratio/3, 1);
                    fast_timestep      = (timestep / three) / static_cast<double>(nsubsteps);
                }
                stage_eval_time = time + timestep / three;
            }
            if (nrk == 1) {
                if (inner_stepping_off) {
                    nsubsteps = 1;
                    fast_timestep      = half_value * timestep;
                } else {
                    nsubsteps = std::max(inner_step_ratio/2, 1);
                    fast_timestep      = (half_value * timestep) / static_cast<double>(nsubsteps);
                }
                stage_eval_time = time + timestep / two;
            }
            if (nrk == 2) {
                if (inner_stepping_off) {
                    nsubsteps = 1;
                    fast_timestep      = timestep;
                } else {
                    nsubsteps = inner_step_ratio;
                    fast_timestep      = timestep / static_cast<double>(nsubsteps);
                }
                stage_eval_time = time + timestep;
            }


            slow_rhs_prep(*slow_forcing, S_old, S_new, time, prior_time_stage, stage_eval_time, nrk);

            amrex::Real inv_inner_steps = one / static_cast<amrex::Real>(nsubsteps);

            if (!inner_stepping_off)
            {
                for (int ks = 0; ks < nsubsteps; ++ks)
                {
                    acoustic_inner_step(ks, nsubsteps, nrk, *slow_forcing, S_old, S_new, *state_sum, fast_timestep, timestep, inv_inner_steps,
                                         time + ks*fast_timestep, time + (ks+1) * fast_timestep);

                }

            } else {
                skip_inner_step_fun(*state_sum, S_old, *slow_forcing, time + nsubsteps*fast_timestep, nsubsteps*fast_timestep, nrk);
            }

            slow_rhs_post(*slow_forcing, S_old, S_new, *state_sum, time, prior_time_stage, stage_eval_time, nrk);
          }

        } else {
            const bool l_is_midpoint_scheme = (stepping_scheme == IntegratorKind::MidPoint);

            for (int nrk = 0; nrk < 2; nrk++)
            {
                prior_time_stage = stage_eval_time;

                nsubsteps  = 1;
                fast_timestep       = (l_is_midpoint_scheme && (nrk == 0)) ? half_value * timestep : timestep;
                stage_eval_time = time + nsubsteps * fast_timestep;

                slow_rhs_prep(*slow_forcing, S_old, S_new, time, prior_time_stage, stage_eval_time, nrk);

                skip_inner_step_fun(*state_sum, S_old, *slow_forcing, time + nsubsteps*fast_timestep, nsubsteps*fast_timestep, nrk);

                slow_rhs_post(*slow_forcing, S_old, S_new, *state_sum, time, prior_time_stage, stage_eval_time, nrk);
            }
        }

        return timestep;
    }

    void map_data (std::function<void(T&)> Map)
    {
        for (auto& F : owned_storage) {
            Map(*F);
        }
    }
};

#endif
