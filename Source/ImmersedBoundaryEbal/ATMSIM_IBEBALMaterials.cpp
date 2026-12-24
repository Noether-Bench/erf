#include "ATMSIM_IBEBALMaterials.H"
#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <sstream>
#include <set>
#include <cstring>
#include <algorithm>

using namespace amrex;

namespace {
std::string strip (std::string s)
{
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }), s.end());
    return s;
}
}

Vector<IbEbalMaterial>
read_ibebal_materials (const std::string& file)
{
    static_assert(std::is_trivially_copyable<IbEbalMaterial>::value, "IbEbalMaterial must be broadcastable");
    Vector<IbEbalMaterial> table;
    int n = 0;
    if (ParallelDescriptor::IOProcessor()) {
        std::ifstream in(file);
        if (!in.good()) { Abort("sim.ibebal.material_path: cannot open '" + file + "'"); }
        std::string line;
        if (!std::getline(in, line)) { Abort("sim.ibebal.material_path: empty file '" + file + "'"); }
        if (line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF) { line.erase(0, 3); }
        const std::string expected = "material_key,name,shortwave_refl,emit_factor,k_therm_W_per_mK,rho_cp_J_per_m3K,thickness_m,description";
        if (strip(line) != expected) {
            Abort("sim.ibebal.material_path: header must be '" + expected + "', got '" + line + "'");
        }
        std::set<int> seen;
        while (std::getline(in, line)) {
            if (strip(line).empty() || line[0] == '#') { continue; }
            std::stringstream ss(line);
            std::string f;
            IbEbalMaterial m;
            std::getline(ss, f, ','); m.material_key = std::stoi(strip(f));
            std::getline(ss, f, ','); f = strip(f); std::strncpy(m.name, f.c_str(), sizeof(m.name) - 1); m.name[sizeof(m.name) - 1] = '\0';
            std::getline(ss, f, ','); m.shortwave_refl     = std::stod(strip(f));
            std::getline(ss, f, ','); m.emit_factor = std::stod(strip(f));
            std::getline(ss, f, ','); m.conduct_coef    = std::stod(strip(f));
            std::getline(ss, f, ','); m.vol_heat_cap     = std::stod(strip(f));
            std::getline(ss, f, ','); m.slab_depth  = std::stod(strip(f));
            if (ss.fail()) { Abort("sim.ibebal.material_path: short row in '" + file + "': " + line); }
            if (!seen.insert(m.material_key).second) { Abort("sim.ibebal.material_path: duplicate material_key " + std::to_string(m.material_key)); }
            if (m.shortwave_refl < 0.0 || m.shortwave_refl > 1.0 || m.emit_factor <= 0.0 || m.emit_factor > 1.0 ||
                m.conduct_coef <= 0.0 || m.vol_heat_cap <= 0.0 || m.slab_depth <= 0.0) {
                Abort("sim.ibebal.material_path: material " + std::to_string(m.material_key) + " has a value outside its range");
            }
            table.push_back(m);
        }
        n = static_cast<int>(table.size());
        if (n == 0) { Abort("sim.ibebal.material_path: no materials in '" + file + "'"); }
    }
    ParallelDescriptor::Bcast(&n, 1, ParallelDescriptor::IOProcessorNumber());
    table.resize(n);
    ParallelDescriptor::Bcast(reinterpret_cast<char*>(table.data()), n * sizeof(IbEbalMaterial),
                              ParallelDescriptor::IOProcessorNumber());
    return table;
}
