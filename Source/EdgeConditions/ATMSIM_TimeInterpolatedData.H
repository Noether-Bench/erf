#ifndef ATMSIM_TIME_BRACKETED_FIELDS_H_
#define ATMSIM_TIME_BRACKETED_FIELDS_H_

#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>
#include <AMReX_REAL.H>

#include <utility>

struct TimeBracketedFields {
    TimeBracketedFields () = default;

    TimeBracketedFields (double time) : m_time(time) {}

    ~TimeBracketedFields () {
        clear();
    }

    TimeBracketedFields (TimeBracketedFields&& other) noexcept
        : m_data(std::move(other.m_data)),
          m_owned_flags(std::move(other.m_owned_flags)),
          m_time(other.m_time)
    {
        other.m_data.clear();
        other.m_owned_flags.clear();
    }

    TimeBracketedFields& operator= (TimeBracketedFields&& other) noexcept {
        if (this != &other) {
            clear();
            m_data      = std::move(other.m_data);
            m_owned_flags = std::move(other.m_owned_flags);
            m_time      = other.m_time;
            other.m_data.clear();
            other.m_owned_flags.clear();
        }
        return *this;
    }

    TimeBracketedFields (const TimeBracketedFields& other) = delete;

    TimeBracketedFields& operator= (const TimeBracketedFields& other) = delete;

    void assign_time (double time) {
        m_time = time;
    }

    [[nodiscard]] double get_time () const { return m_time; }

    void append_var (amrex::MultiFab* var_ptr, int owned_flag) {
        m_data.push_back(var_ptr);
        m_owned_flags.push_back(owned_flag);
    }

    amrex::MultiFab& var_at (int comp_var_idx) {
        return *m_data[comp_var_idx];
    }

    int num_var_names () { return m_data.size(); }

    void clear () {
        for (int i = 0; i < num_var_names(); ++i) {
            if (m_owned_flags[i] == 1) {
                m_data[i]->clear();
                delete m_data[i];
            }
        }

        m_data.clear();
        m_owned_flags.clear();
        m_time = 0.0;
    }

private:
    amrex::Vector<amrex::MultiFab*> m_data;
    amrex::Vector<int> m_owned_flags;
    double m_time = 0.0;
};

#endif
