#ifndef ATMSIM_PARTICLE_REGISTRY_H_
#define ATMSIM_PARTICLE_REGISTRY_H_


#include <map>
#include <vector>
#include <list>
#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Vector.H>
#include <AMReX_Gpu.H>

#include <ATMSIMPC.H>


typedef std::map<std::string, ATMSIMPC*> SpeciesTable;
typedef std::vector<std::string> SpeciesNameVector;
typedef std::list<std::string> SpeciesNameList;

class ParticleRegistry
{
    public:

        ParticleRegistry ()
        {
            BL_PROFILE("ParticleRegistry::ParticleRegistry()");

            amrex::ParmParse pp("particles");
            m_plot_disabled = false;
            pp.queryAdd("disable_plt", m_plot_disabled);

            m_species_table.clear();
            m_active_names.clear();
            m_pending_names.clear();
        }

        ~ParticleRegistry ()
        {
            BL_PROFILE("ParticleRegistry::~ParticleRegistry()");
            for (SpeciesNameVector::size_type i = 0; i < m_active_names.size(); i++) {
                auto particles( m_species_table[m_active_names[i]] );
                delete particles;
            }
            m_species_table.clear();
            m_active_names.clear();
            m_pending_names.clear();
        }

        void writePlotFile ( const std::string& a_restart_path,
                             const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& a_nodal_z_coords ) const
        {
            BL_PROFILE("ParticleRegistry::writePlotFile");
            if (!m_plot_disabled) {
                for (SpeciesNameVector::size_type i = 0; i < m_active_names.size(); i++) {
                    auto name( m_active_names[i] );
                    auto particles( m_species_table.at(name) );
                    particles->ConvertCoordToHeight(a_nodal_z_coords);
                    particles->WritePlotFile(a_restart_path, name, particles->varNames());
                    particles->ConvertHeightToCoord(a_nodal_z_coords);
                }
            }
        }

        void Checkpoint ( const std::string& a_restart_path ) const
        {
            BL_PROFILE("ParticleRegistry::Checkpoint()");
            for (SpeciesNameVector::size_type i = 0; i < m_active_names.size(); i++) {
                auto name( m_active_names[i] );
                auto particles( m_species_table.at(name) );
                particles->Checkpoint( a_restart_path, name, true, particles->varNames() );
            }
        }

        void FetchMeshPlotVarNames ( amrex::Vector<std::string>& a_names ) const
        {
            BL_PROFILE("ParticleRegistry::FetchMeshPlotVarNames()");
            a_names.clear();
            for (SpeciesNameVector::size_type i = 0; i < m_active_names.size(); i++) {
                auto name( m_active_names[i] );
                auto particles( m_species_table.at(name) );

                auto var_names = particles->meshFieldLabels();
                for (int n = 0; n < var_names.size(); n++) {
                    a_names.push_back( std::string(name+"_"+var_names[n]) );
                }
            }
        }

        void FetchMeshPlotVar (   const std::string&      a_field_name,
                                amrex::MultiFab&        a_mf,
                                const amrex::MultiFab&  a_nodal_z_coords,
                                const int               a_lev )
        {
            BL_PROFILE("ParticleRegistry::FetchMeshPlotVar()");
            for (SpeciesNameVector::size_type i = 0; i < m_active_names.size(); i++) {
                auto species_label( m_active_names[i] );
                auto particles( m_species_table.at(species_label) );

                auto species_plot_vars = particles->meshFieldLabels();

                for (int n = 0; n < species_plot_vars.size(); n++) {

                    std::string var_name = species_label+"_"+species_plot_vars[n];
                    if ( var_name == a_field_name ) {
                        particles->computeMeshField(species_plot_vars[n], a_mf, a_nodal_z_coords, a_lev);
                        return;
                    }
                }
            }
            amrex::Abort("Requested var_name not found in ParticleRegistry::FetchMeshPlotVar");
        }

        inline void Redistribute ()
        {
            BL_PROFILE("ParticleRegistry::Redistribute()");
            for (SpeciesNameVector::size_type i = 0; i < m_active_names.size(); i++) {
                m_species_table[m_active_names[i]]->Redistribute();
            }
        }

        inline void Redistribute (
            const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&  )
        {
            BL_PROFILE("ParticleRegistry::Redistribute(z_phys_nd)");
            for (SpeciesNameVector::size_type i = 0; i < m_active_names.size(); i++) {
                auto* pc = m_species_table[m_active_names[i]];
                pc->Redistribute();
                pc->AdjustParticlesAtLevelBoundary();
            }
        }

        inline bool ContainsSpecies ( const std::string& a_name )
        {
            BL_PROFILE("ParticleRegistry::ContainsSpecies()");
            SpeciesTable::iterator it (m_species_table.find(a_name));
            if (it == m_species_table.end()) {
                return false;
            } else {
                return true;
            }
        }

        inline ATMSIMPC* FetchSpecies ( const std::string& a_name )
        {
            BL_PROFILE("ParticleRegistry::FetchSpecies()");
            SpeciesTable::iterator it (m_species_table.find(a_name));
            if (it == m_species_table.end()) {
                amrex::Print()  << "ERROR: unable to find particle species with name \""
                                << a_name << "\"!";
                return nullptr;
            } else {
                return it->second;
            }
        }

        inline ATMSIMPC* operator[] ( const std::string& a_name )
        {
            BL_PROFILE("ParticleRegistry::operator[]");
            SpeciesTable::iterator it (m_species_table.find(a_name));
            if (it == m_species_table.end()) {
                amrex::Print()  << "ERROR: unable to find particle species with name \""
                                << a_name << "\"!";
                return nullptr;
            } else {
                return it->second;
            }
        }

        inline const ATMSIMPC* FetchSpecies ( const std::string& a_name ) const
        {
            BL_PROFILE("ParticleRegistry::FetchSpecies()");
            SpeciesTable::const_iterator it (m_species_table.find(a_name));
            if (it == m_species_table.end()) {
                amrex::Print()  << "ERROR: unable to find particle species with name \""
                                << a_name << "\"!";
                return nullptr;
            } else {
                return it->second;
            }
        }

        inline const ATMSIMPC* operator[] ( const std::string& a_name ) const
        {
            BL_PROFILE("ParticleRegistry::operator[]");
            SpeciesTable::const_iterator it (m_species_table.find(a_name));
            if (it == m_species_table.end()) {
                amrex::Print()  << "ERROR: unable to find particle species with name \""
                                << a_name << "\"!";
                return nullptr;
            } else {
                return it->second;
            }
        }

        inline void insertSpecies (const std::string&  a_name,
                              ATMSIMPC* const        a_pc )
        {
            BL_PROFILE("ParticleRegistry::insertSpecies()");
            AMREX_ASSERT(!contains(a_name));
            m_species_table[a_name] = a_pc;
            m_active_names.push_back(a_name);
        }

        inline void registerName (const std::string& a_name )
        {
            BL_PROFILE("ParticleRegistry::registerName()");
            m_pending_names.push_back(a_name);
        }

        inline const SpeciesNameVector& activeNames () const
        {
            BL_PROFILE("ParticleRegistry::activeNames()");
            return m_active_names;
        }

        inline SpeciesNameList& pendingNames ()
        {
            BL_PROFILE("ParticleRegistry::pendingNames()");
            return m_pending_names;
        }

        inline bool contains ( const std::string& a_name ) const
        {
            BL_PROFILE("ParticleRegistry::contains()");
            SpeciesTable::const_iterator it (m_species_table.find(a_name));
            return (it != m_species_table.end());
        }

        inline bool isEmpty () const
        {
            BL_PROFILE("ParticleRegistry::isEmpty()");
            return (m_species_table.size() == 0);
        }


    private:

        SpeciesTable m_species_table;
        SpeciesNameVector m_active_names;
        SpeciesNameList m_pending_names;

        bool m_plot_disabled;
};

#endif
