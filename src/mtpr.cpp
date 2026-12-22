/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */

#include <algorithm>
#include <limits>
#include <random>
#include <sstream>
#include "mtpr.h"
#include "mtpr_flat_core.h"


using namespace std;


void MLMTPR::Load(const string& filename)
{
    ifstream ifs(filename);
    if (!ifs.is_open())
        ERROR((string)"Cannot open " + filename);

    string tmpstr;
    auto header = [&]() {
        string line;
        getline(ifs, line);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return line;
    };
    if (header() != "MTP")
        ERROR("Can read only MTP format potentials");
    if (header() != "version = 1.1.0")
        ERROR("MTP file must have version \"1.1.0\"");

    // Loading a selection state may reuse an existing model. Optional
    // fields must start from the same defaults as a fresh model.
    ReleaseBasis();
    grad_cache_cfg_ = nullptr;
    alpha_count = 0;
    scaling = 1.0;
    mbasis_size = 1;
    pot_desc.clear();
    mbasis_type.clear();
    atomic_numbers.clear();
    reg_vector.clear();
    cfg_magnetic_basis_val.resize(0, 0);
    cfg_magnetic_basis_der.resize(0, 0);
    // These arrays otherwise resize only when the neighbor count changes.
    moment_ders.resize(0, 0, 0);
    basis_ders.resize(0, 0, 0);
    moment_jacobian_.resize(0, 0, 0);

    // name/description reading block
    ifs >> tmpstr;
    if (tmpstr == "potential_name") // optional
    {
        ifs.ignore(2);
        ifs >> pot_desc;
        ifs >> tmpstr;
    }

    if (tmpstr == "scaling") // optional
    {
        ifs.ignore(2);
        ifs >> scaling;
        ifs >> tmpstr;
    }

    if (tmpstr == "species_count")
    {
        ifs.ignore(2);
        ifs >> species_count;
        ifs >> tmpstr;

    }
    else
        species_count=0;

    if (tmpstr == "potential_tag")
    {
        getline(ifs, tmpstr);
        ifs >> tmpstr;
    }

    if (tmpstr != "radial_basis_type")
        ERROR("Error reading .mtp file \""+filename+"\"");
    ifs.ignore(2);
    ifs >> rbasis_type;
    
    if (rbasis_type == "BChebyshev") {
        p_RadialBasis = new Basis_Chebyshev(ifs);
    }
    else if (rbasis_type == "BChebyshev_repuls") {
        p_RadialBasis = new Basis_Chebyshev_repuls(ifs);
    }
    else if (rbasis_type == "RBChebyshev") {
        p_RadialBasis = new RB_Chebyshev(ifs);
    }
    else if (rbasis_type == "RBChebyshev_repuls") {
        p_RadialBasis = new RB_Chebyshev_repuls(ifs);
    }
    else if (rbasis_type == "RBShapeev") {
        p_RadialBasis = new Basis_Shapeev(ifs);
        Warning("Non-linear MTP is not fully compatible with RBShapeev");
    }
    else if (rbasis_type == "RBTaylor") {
        p_RadialBasis = new Basis_Taylor(ifs);
    }
    else
        ERROR("Wrong radial basis type");

    // We do not need double scaling
    if (p_RadialBasis->scaling != 1.0) {
        scaling *= p_RadialBasis->scaling;
        p_RadialBasis->scaling = 1.0;
    }

    ifs >> tmpstr;
    if (tmpstr == "magnetic_basis_type") {
        ifs.ignore(2);
        ifs >> mbasis_type;
        if (mbasis_type == "BChebyshev") {
            p_MagneticBasis = new Basis_Chebyshev(ifs);
        }
        else if (mbasis_type == "BChebyshev_repuls") {
            p_MagneticBasis = new Basis_Chebyshev_repuls(ifs);
        }
        else if (mbasis_type == "RBChebyshev") {
            p_MagneticBasis = new RB_Chebyshev(ifs);
        }
        else if (mbasis_type == "RBChebyshev_repuls") {
            p_MagneticBasis = new RB_Chebyshev_repuls(ifs);
        }
        else if (mbasis_type == "RBShapeev") {
            p_MagneticBasis = new Basis_Shapeev(ifs);
        }
        else if (mbasis_type == "RBTaylor") {
            p_MagneticBasis = new Basis_Taylor(ifs);
        }
        else if (mbasis_type == "") {
            ;
        }
        else
            ERROR("Wrong magnetic basis type");

        mbasis_size = p_MagneticBasis->size;

        // We do not need double scaling
        /*if (p_MagneticBasis->scaling != 1.0) {
            scaling *= p_MagneticBasis->scaling;
            p_MagneticBasis->scaling = 1.0;
        }*/
        ifs >> tmpstr;
    }

    if (tmpstr != "radial_funcs_count")
        ERROR("Error reading .mtp file");
    ifs.ignore(2);
    ifs >> radial_func_count;
    if (ifs.fail() || radial_func_count < 1)
        ERROR("Invalid radial function count in \""+filename+"\"");

    //Radial coeffs initialization
    int pairs_count = species_count*species_count;           //number of species pairs
    int mbasis_size2 = mbasis_size*mbasis_size;              //squared magnetic basis size
    //cout << mbasis_size2 << endl;

    char foo = ' ';

    regression_coeffs.resize(pairs_count*radial_func_count*(p_RadialBasis->size*mbasis_size2));

    //cout << "MTPR pairs_count = " << pairs_count << endl;
    //if(inited) cout << "MTPR inited" << endl; else cout << "MTPR NOT inited" << endl;
    //if (pairs_count>0)
    //    inited = true;
    
    int type1 = -1, type2 = -1;
    string tmp = "";

    ifs >> tmpstr;
    if (tmpstr == "radial_coeffs")
    {
        for (int s1 = 0; s1 < species_count; s1++)					//loads the radial coefficients for each pair of atomic species
            for (int s2 = 0; s2 < species_count; s2++)
            {
                //ifs >>foo >> foo >> foo;
                ifs >> tmpstr;
				
                if (tmpstr[1] == '-') {                        //first atomic type
                    type1 = stoi(tmpstr.substr(0, 1));
                    type2 = stoi(tmpstr.substr(2, tmpstr.length()-2));
                }
                else if (tmpstr[2] == '-') {					//second atomic type
                    type1 = stoi(tmpstr.substr(0, 2));
                    type2 = stoi(tmpstr.substr(3, tmpstr.length() - 3));
                }

                if (std::find(atomic_numbers.begin(), atomic_numbers.end(), type1) == atomic_numbers.end())  //add atomic type to the list if not done yet
                    atomic_numbers.push_back(type1);

                if (std::find(atomic_numbers.begin(), atomic_numbers.end(), type2) == atomic_numbers.end())  //add atomic type to the list if not done yet
                    atomic_numbers.push_back(type2);

                double t;

                for (int i = 0; i < radial_func_count; i++)
                {
                    ifs >> foo;

                    for (int j = 0; j < p_RadialBasis->size; j++) { //reading the coefficients from file
                        for (int ii = 0; ii < mbasis_size; ii++) {
                            for (int jj = 0; jj < mbasis_size; jj++) {
                                ifs >> t >> foo;
                                regression_coeffs[(s1*species_count+s2)*radial_func_count*(p_RadialBasis->size*mbasis_size2) +
                                    mbasis_size2*(i*(p_RadialBasis->size) + j) + ii*mbasis_size + jj] = t;
                            }
                        }
                    }
                }
            }
        ifs >> tmpstr;
		inited = true;
    }
    else
    {
		inited = false;

        for(int i=0;i<species_count;i++)
		atomic_numbers.push_back(i);

        //cout << "Radial coeffs not found, initializing defaults" << endl;
        regression_coeffs.resize(species_count*species_count*radial_func_count*(p_RadialBasis->size*mbasis_size2));

        for (pairs_count = 0; pairs_count < species_count*species_count; pairs_count++)
            for (int i = 0; i < radial_func_count; i++)
            {
                for (int j = 0; j < p_RadialBasis->size; j++) {
                    for (int ii = 0; ii < mbasis_size; ii++) {
                        for (int jj = 0; jj < mbasis_size; jj++) {
                    regression_coeffs[pairs_count*radial_func_count*(p_RadialBasis->size*mbasis_size2) +
                    mbasis_size2*(i*(p_RadialBasis->size) + j) + ii*mbasis_size + jj] = 1e-6 + i*1e-7 + j*1e-7;
                        }
                    }
               }

                // Keep the seed in this function's coefficient row even
                // when there are more radial functions than basis values.
                const int idx = (pairs_count*radial_func_count + i) * p_RadialBasis->size
                              + min(i, p_RadialBasis->size - 1);
                for (int k = 0; k < mbasis_size2; ++k)
                    regression_coeffs[idx*mbasis_size2 + k] = 1e-3*(pairs_count+1) + i*1e-4;
            }
    }

    if (tmpstr != "alpha_moments_count")
        ERROR("Error reading .mtp file \""+filename+"\"");
    ifs.ignore(2);
    ifs >> alpha_moments_count;
    if (ifs.fail())
        ERROR("Error reading .mtp file \""+filename+"\"");

    ifs >> tmpstr;
    if (tmpstr != "alpha_index_basic_count")
        ERROR("Error reading .mtp file");
    ifs.ignore(2);
    ifs >> alpha_index_basic_count;
    if (ifs.fail() || alpha_index_basic_count < 0 || alpha_index_basic_count > alpha_moments_count)
        ERROR("Error reading .mtp file \""+filename+"\"");

    ifs >> tmpstr;
    if (tmpstr != "alpha_index_basic")
        ERROR("Error reading .mtp file \""+filename+"\"");
    ifs.ignore(4);

    alpha_index_basic = new int[alpha_index_basic_count][4];    
    if (alpha_index_basic == nullptr)
        ERROR("Memory allocation error");

    int radial_func_max = -1;
    for (int i = 0; i < alpha_index_basic_count; i++)
    {
        char tmpch;
        ifs.ignore(1000, '{');
        ifs >> alpha_index_basic[i][0] >> tmpch >> alpha_index_basic[i][1] >> tmpch >> alpha_index_basic[i][2] >> tmpch >> alpha_index_basic[i][3];
        if (ifs.fail())
            ERROR("Error reading .mtp file \""+filename+"\"");

        const int* a = alpha_index_basic[i];
        if (a[0] < 0 || a[0] >= radial_func_count || a[1] < 0 || a[2] < 0 || a[3] < 0 ||
            1LL + a[1] + a[2] + a[3] > std::numeric_limits<int>::max() / 3)
            ERROR("Invalid basic moment in \""+filename+"\"");
        if (alpha_index_basic[i][0]>radial_func_max)
            radial_func_max = alpha_index_basic[i][0];
    }

    if (radial_func_max!=radial_func_count-1)
        ERROR("Wrong number of radial functions specified in \""+filename+"\"");
    BuildFlatPlan();

    ifs.ignore(1000, '\n');

    ifs >> tmpstr;
    if (tmpstr != "alpha_index_times_count")
        ERROR("Error reading .mtp file \""+filename+"\"");
    ifs.ignore(2);
    ifs >> alpha_index_times_count;
    if (ifs.fail() || alpha_index_times_count < 0)
        ERROR("Error reading .mtp file \""+filename+"\"");

    ifs >> tmpstr;
    if (tmpstr != "alpha_index_times")
        ERROR("Error reading .mtp file \""+filename+"\"");
    ifs.ignore(4);

    alpha_index_times = new int[alpha_index_times_count][4];    
    if (alpha_index_times == nullptr)
        ERROR("Memory allocation error \""+filename+"\"");

    for (int i = 0; i < alpha_index_times_count; i++)
    {
        char tmpch;
        ifs.ignore(1000, '{');
        ifs >> alpha_index_times[i][0] >> tmpch >> alpha_index_times[i][1] >> tmpch >> alpha_index_times[i][2] >> tmpch >> alpha_index_times[i][3];
        if (ifs.fail())
            ERROR("Error reading .mtp file \""+filename+"\"");
        for (int k : {0, 1, 3})
            if (alpha_index_times[i][k] < 0 || alpha_index_times[i][k] >= alpha_moments_count)
                ERROR("Invalid moment product in \""+filename+"\"");
    }

    // whether every moment is complete before it is used as a factor (generated bases are)
    {
        std::vector<int> last(alpha_moments_count, -1);
        for (int i = 0; i < alpha_index_times_count; i++)
            last[alpha_index_times[i][3]] = i;
        chain_ordered_ = true;
        for (int i = 0; i < alpha_index_times_count; i++)
            if (last[alpha_index_times[i][0]] >= i || last[alpha_index_times[i][1]] >= i)
                chain_ordered_ = false;
    }
    BuildFlatChain();

    ifs.ignore(1000, '\n');

    ifs >> tmpstr;
    if (tmpstr != "alpha_scalar_moments")
        ERROR("Error reading .mtp file \""+filename+"\"");
    ifs.ignore(2);
    ifs >> alpha_scalar_moments;
    if (ifs.fail() || alpha_scalar_moments < 0)
        ERROR("Error reading .mtp file \""+filename+"\"");

    alpha_moment_mapping = new int[alpha_scalar_moments];
    if (alpha_moment_mapping == nullptr)
        ERROR("Memory allocation error");

    ifs >> tmpstr;
    if (tmpstr != "alpha_moment_mapping")
        ERROR("Error reading .mtp file \""+filename+"\"");
    ifs.ignore(4);
    for (int i = 0; i < alpha_scalar_moments; i++)
    {
        char tmpch = ' ';
        ifs >> alpha_moment_mapping[i] >> tmpch;
        if (ifs.fail() || alpha_moment_mapping[i] < 0 || alpha_moment_mapping[i] >= alpha_moments_count)
            ERROR("Error reading .mtp file \""+filename+"\"");
    }
    ifs.ignore(1000, '\n');

    alpha_count = alpha_scalar_moments + 1;

    //Reading linear coeffs
    ifs >> tmpstr;
    if (tmpstr != "species_coeffs")
    {
        inited = false;
        //cout << "Linear coeffs not found, initializing defaults, species_count = " << species_count << endl;
		regression_coeffs.resize(Rsize() + alpha_count + species_count - 1);
        for (int i = 0; i < alpha_count + species_count - 1; i++)
            linear_coeffs(i) = 1e-3;
    }
    else
    {
        ifs.ignore(4);
        regression_coeffs.resize(Rsize() +species_count);
        for (int i = 0; i < species_count; i++)
            ifs >> linear_coeffs(i) >> foo;

        ifs >> tmpstr;

        if (tmpstr != "moment_coeffs")
            ERROR("Cannot read linear coeffs from \""+filename+"\"");

        ifs.ignore(2);
        regression_coeffs.resize(Rsize() + alpha_count + species_count - 1);
        ifs.ignore(10, '{');

        for (int i = 0; i < alpha_count - 1; i++)
            ifs >> linear_coeffs(i + species_count) >> foo;
    }
    
    MemAlloc();
}

void MLMTPR::Save(const string& filename)
{
    SaveCheckpoint(filename, nullptr);
}

void MLMTPR::SaveCheckpoint(const string& filename, string* indices)
{
    ofstream ofs(filename);
    ofs.setf(ios::scientific);
    ofs.precision(15);

    ofs << "MTP\n";
    ofs << "version = 1.1.0\n";
    ofs << "potential_name = " << pot_desc << endl;
    if(scaling != 1.0)
        ofs << "scaling = " << scaling << endl;
    if (inited)
        ofs << "species_count = " << species_count << endl;
    ofs << "potential_tag = " << "" << endl;
    p_RadialBasis->WriteBasis(ofs);
    if (p_MagneticBasis) {
        ofs << "magnetic_basis_type = " << p_MagneticBasis->GetRBTypeString() << '\n';
        //if (scaling != 1.0)
        //    ofs << "\tscaling = " << p_MagneticBasis->scaling << '\n';
        ofs << "\tmin_val = " << p_MagneticBasis->min_val << '\n'
            << "\tmax_val = " << p_MagneticBasis->max_val << '\n'
            << "\tbasis_size = " << p_MagneticBasis->size << '\n';
    }
    ofs << "\tradial_funcs_count = " << radial_func_count << '\n';
    ofs << "\tradial_coeffs" << '\n';

    int q = 0;
    if (inited)
    {
    for (int i = 0; i < species_count; i++)
        for (int j = 0; j < species_count; j++)
        {
            ofs <<"\t\t"<< atomic_numbers[i] << "-" << atomic_numbers[j] << "\n";
            for (int k = 0; k < radial_func_count; k++)
            {
                ofs << "\t\t\t{";
                for (int l = 0; l < p_RadialBasis->size; l++)
                {
                    for (int ii = 0; ii < mbasis_size; ii++)
                    {
                        for (int jj = 0; jj < mbasis_size; jj++)
                        {
                            ofs << regression_coeffs[q++];
                            if (l*mbasis_size*mbasis_size+ii*mbasis_size+jj != p_RadialBasis->size*mbasis_size*mbasis_size - 1)
                                ofs << ", ";
                            else
                                ofs << "}" << endl;
                        }
                    }
                }
            }
        }
    }

    if (!indices) {
        WriteMomentIndices(ofs);
    } else {
        if (indices->empty()) {
            ostringstream text;
            text.imbue(ofs.getloc());
            WriteMomentIndices(text);
            *indices = text.str();
        }
        ofs << *indices;
    }

    if (inited)
    {
        ofs << "species_coeffs = {";
        for (int i = 0; i < species_count; i++)
        {
            if (i != 0)
                ofs << ", ";
            ofs << linear_coeffs(i);
        }
        ofs << '}' << endl;

        ofs << "moment_coeffs = {";
        for (int i = 0; i < alpha_count - 1; i++)
        {
            if (i != 0)
                ofs << ", ";
            ofs << linear_coeffs(i + species_count);
        }
        ofs << '}';
    }
    ofs.close();
}

void MLMTPR::WriteMomentIndices(ostream& ofs) const
{
    ofs << "alpha_moments_count = " << alpha_moments_count << '\n';
    ofs << "alpha_index_basic_count = " << alpha_index_basic_count << '\n';
    ofs << "alpha_index_basic = {";
    for (int i = 0; i < alpha_index_basic_count; i++)
    {
        ofs << '{'
            << alpha_index_basic[i][0] << ", "
            << alpha_index_basic[i][1] << ", "
            << alpha_index_basic[i][2] << ", "
            << alpha_index_basic[i][3] << "}";
        if (i < alpha_index_basic_count - 1)
            ofs << ", ";
    }
    ofs << "}\n";
    ofs << "alpha_index_times_count = " << alpha_index_times_count << '\n';
    ofs << "alpha_index_times = {";
    for (int i = 0; i < alpha_index_times_count; i++)
    {
        ofs << '{'
            << alpha_index_times[i][0] << ", "
            << alpha_index_times[i][1] << ", "
            << alpha_index_times[i][2] << ", "
            << alpha_index_times[i][3] << "}";
        if (i < alpha_index_times_count - 1)
            ofs << ", ";
    }
    ofs << "}\n";
    ofs << "alpha_scalar_moments = " << alpha_scalar_moments << '\n';
    ofs << "alpha_moment_mapping = {";
    for (int i = 0; i < alpha_scalar_moments - 1; i++)
        ofs << alpha_moment_mapping[i] << ", ";
    ofs << alpha_moment_mapping[alpha_scalar_moments - 1] << "}\n";
}

void MLMTPR::CalcEFSComponents(Configuration& cfg)
{
    int n = alpha_count + species_count - 1;

    if (cfg.nbh_cutoff != p_RadialBasis->max_val)
        cfg.InitNbhs(p_RadialBasis->max_val);

    forces_cmpnts.resize(cfg.size(), n, 3);

    FillWithZero(energy_cmpnts);
    forces_cmpnts.set(0);
    stress_cmpnts.set(0);

    InitMagMomBasis(cfg);

    for (Neighborhood& nbh : cfg.nbhs) 
    {
        CalcBasisFuncsDers(nbh);

        int type_central = type_from_atomic_number(nbh.my_type); //type_from_atomic_number() function is used here and everywhere in the mtpr.cpp to provide compatibility with absolute atomic numeration

        if (type_central >= species_count)
            throw MlipException("Too few species count in the MTP potential!");

        energy_cmpnts[type_central] += basis_vals[0];

        for (int k = species_count; k < n; k++) {
            int i = k - species_count + 1;

            energy_cmpnts[k] += basis_vals[i];

            for (int j = 0; j < nbh.count; j++)
                for (int a = 0; a < 3; a++) {
                    forces_cmpnts(nbh.my_ind, k, a) += basis_ders(i, j, a);
                    forces_cmpnts(nbh.inds[j], k, a) -= basis_ders(i, j, a);
                }

            for (int j = 0; j < nbh.count; j++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        stress_cmpnts(k,a,b) -= basis_ders(i, j, a) * nbh.vecs[j][b];
        }
    }
}

void MLMTPR::CalcEComponents(Configuration& cfg)
{
    int n = alpha_count + species_count - 1;

    if (cfg.nbh_cutoff != p_RadialBasis->max_val)
        cfg.InitNbhs(p_RadialBasis->max_val); 

    FillWithZero(energy_cmpnts);

    InitMagMomBasis(cfg);

    for (Neighborhood& nbh : cfg.nbhs) 
    {
        CalcBasisFuncs(nbh, basis_vals);

        int type_central = type_from_atomic_number(nbh.my_type);

        if (type_central >=species_count)
            throw MlipException("Too few species count in the MTP potential!");

        energy_cmpnts[type_central] += basis_vals[0];

        for (int k = species_count; k < n; k++)
        {
            int i = k - species_count + 1;
            energy_cmpnts[k] += basis_vals[i];
        }
    }
}

void MLMTPR::CalcBasisFuncs(Neighborhood& nbh, std::vector<double>& bf_vals)
{
    bool magmom_treating = (cfg_magnetic_basis_val.size2 > 1); // switches off magnetic staff if false

    int C = species_count;                          //number of different species in current potential
    int K = radial_func_count;                      //number of radial functions in current potential
    int R = p_RadialBasis->size;                    //number of Chebyshev polynomials constituting one radial function
    int M = mbasis_size;                            //size of magnetic basis size

    for (int i = 0; i < alpha_moments_count; i++)
        moment_vals[i] = 0;

    // max_alpha_index_basic calculation
    int max_alpha_index_basic = 0;
    for (int i = 0; i < alpha_index_basic_count; i++)
        max_alpha_index_basic = max(max_alpha_index_basic,
            alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3]);
    max_alpha_index_basic++;
    dist_powers_.resize(max_alpha_index_basic);
    coords_powers_.resize(max_alpha_index_basic);

    int type_central = type_from_atomic_number(nbh.my_type);

    if (type_central>=species_count)
            throw MlipException("Too few species count in the MTP potential!");

    for (int j = 0; j < nbh.count; j++) {
        const Vector3& NeighbVect_j = nbh.vecs[j];

        // calculates vals and ders for j-th atom in the neighborhood
        p_RadialBasis->CalcDers(nbh.dists[j]);
        for (int xi = 0; xi < p_RadialBasis->size; xi++)
            p_RadialBasis->vals[xi] *= scaling;
        for (int xi = 0; xi < p_RadialBasis->size; xi++)
            p_RadialBasis->ders[xi] *= scaling;

        int type_outer = type_from_atomic_number(nbh.types[j]);
        
        if (type_outer>=species_count)
            throw MlipException("Too few species count in the MTP potential!");

        dist_powers_[0] = 1;
        coords_powers_[0] = Vector3(1, 1, 1);
        for (int k = 1; k < max_alpha_index_basic; k++) {
            dist_powers_[k] = dist_powers_[k - 1] * nbh.dists[j];
            for (int a = 0; a < 3; a++)
                coords_powers_[k][a] = coords_powers_[k-1][a] * NeighbVect_j[a];
        }

        for (int i = 0; i < alpha_index_basic_count; i++) {
            double val = 0;
            int mu = alpha_index_basic[i][0];

            for (int ii = 0; ii < M; ii++) 
                for (int jj = 0; jj < M; jj++)
                {
                    double mag_val_mag_val;
                    if (magmom_treating)
                        mag_val_mag_val = cfg_magnetic_basis_val(nbh.my_ind, ii) *
                        cfg_magnetic_basis_val(nbh.inds[j], jj);
                    else
                        mag_val_mag_val = 1.0;

                    for (int xi = 0; xi < p_RadialBasis->size; xi++)
                        val += regression_coeffs[(type_central*C + type_outer)*K*R*M*M + (mu * R + xi)*M*M + ii*M + jj] *
                               p_RadialBasis->vals[xi] * mag_val_mag_val;
                }

            int k = alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3];
            double powk = 1.0 / dist_powers_[k];
            val *= powk;        

            double pow0 = coords_powers_[alpha_index_basic[i][1]][0];
            double pow1 = coords_powers_[alpha_index_basic[i][2]][1];
            double pow2 = coords_powers_[alpha_index_basic[i][3]][2];

            double mult0 = pow0*pow1*pow2;
            moment_vals[i] += val * mult0;
        }
    }
    // Next: calculating non-elementary b_i
    for (int i = 0; i < alpha_index_times_count; i++) {
        double val0 = moment_vals[alpha_index_times[i][0]];
        double val1 = moment_vals[alpha_index_times[i][1]];
        int val2 = alpha_index_times[i][2];
        moment_vals[alpha_index_times[i][3]] += val2 * val0 * val1;
    }
    // Next: copying all b_i corresponding to scalars into separate arrays,
    // basis_vals and basis_ders
    bf_vals[0] = 1.0;  // setting the constant basis function

    for (int i = 0; i < alpha_scalar_moments; i++) 
        bf_vals[1 + i] = moment_vals[alpha_moment_mapping[i]];
    
}

void MLMTPR::CalcBasisFuncsDers(const Neighborhood& nbh)
{
    bool magmom_treating = (cfg_magnetic_basis_val.size2 > 1); // switches off magnetic staff if false

    int C = species_count;                   //number of different species in current potential
    int K = radial_func_count;               //number of radial functions in current potential
    int R = p_RadialBasis->size;             //number of Chebyshev polynomials constituting one radial function
    int M = mbasis_size;                     //size of magnetic basis size

    if (nbh.count != moment_ders.size2)
        moment_ders.resize(alpha_moments_count, nbh.count, 3);

    for (int i = 0; i < alpha_moments_count; i++)
        moment_vals[i] = 0;

    moment_ders.set(0);

    // max_alpha_index_basic calculation
    int max_alpha_index_basic = 0;
    for (int i = 0; i < alpha_index_basic_count; i++)
        max_alpha_index_basic = max(max_alpha_index_basic,
            alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3]);
    max_alpha_index_basic++;
    dist_powers_.resize(max_alpha_index_basic);
    coords_powers_.resize(max_alpha_index_basic);

    int type_central = type_from_atomic_number(nbh.my_type);

    if (type_central>=species_count)
            throw MlipException("Too few species count in the MTP potential!");

    for (int j = 0; j < nbh.count; j++) {
        const Vector3& NeighbVect_j = nbh.vecs[j];

        // calculates vals and ders for j-th atom in the neighborhood
        p_RadialBasis->CalcDers(nbh.dists[j]);
        for (int xi = 0; xi < p_RadialBasis->size; xi++)
            p_RadialBasis->vals[xi] *= scaling;
        for (int xi = 0; xi < p_RadialBasis->size; xi++)
            p_RadialBasis->ders[xi] *= scaling;

        int type_outer = type_from_atomic_number(nbh.types[j]);

        if (type_outer>=species_count)
            throw MlipException("Too few species count in the MTP potential!");

        dist_powers_[0] = 1;
        coords_powers_[0] = Vector3(1, 1, 1);
        for (int k = 1; k < max_alpha_index_basic; k++) {
            dist_powers_[k] = dist_powers_[k - 1] * nbh.dists[j];
            for (int a = 0; a < 3; a++)
                coords_powers_[k][a] = coords_powers_[k - 1][a] * NeighbVect_j[a];
        }

        for (int i = 0; i < alpha_index_basic_count; i++) {
            double val = 0;
            double der = 0;
            int mu = alpha_index_basic[i][0];

            // here \phi_xi(r) is RadialBasis::vals[xi]
            for (int ii = 0; ii < M; ii++) {
                for (int jj = 0; jj < M; jj++)
                { 
                    double mag_val_mag_val;
                    if (magmom_treating)
                        mag_val_mag_val = cfg_magnetic_basis_val(nbh.my_ind, ii) *
                        cfg_magnetic_basis_val(nbh.inds[j], jj);
                    else
                        mag_val_mag_val = 1.0;

                    for (int xi = 0; xi < p_RadialBasis->size; xi++)
                    {
                        int idx = (type_central*C + type_outer)*K*R*M*M + (mu * R + xi)*M*M + ii*M + jj;
                        val += regression_coeffs[idx] * p_RadialBasis->vals[xi] * mag_val_mag_val;
                        der += regression_coeffs[idx] * p_RadialBasis->ders[xi] * mag_val_mag_val;
                    }
                }
            }

            int k = alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3];
            double powk = 1.0 / dist_powers_[k];
            val *= powk;
            der = der * powk - k * val / nbh.dists[j];

            double pow0 = coords_powers_[alpha_index_basic[i][1]][0];
            double pow1 = coords_powers_[alpha_index_basic[i][2]][1];
            double pow2 = coords_powers_[alpha_index_basic[i][3]][2];

            double mult0 = pow0*pow1*pow2;

            moment_vals[i] += val * mult0;

            mult0 *= der / nbh.dists[j];
            moment_ders(i, j, 0) += mult0 * NeighbVect_j[0];
            moment_ders(i, j, 1) += mult0 * NeighbVect_j[1];
            moment_ders(i, j, 2) += mult0 * NeighbVect_j[2];

            if (alpha_index_basic[i][1] != 0) {
                moment_ders(i, j, 0) += val * alpha_index_basic[i][1]
                    * coords_powers_[alpha_index_basic[i][1] - 1][0]
                    * pow1
                    * pow2;
            }
            if (alpha_index_basic[i][2] != 0) {
                moment_ders(i, j, 1) += val * alpha_index_basic[i][2]
                    * pow0
                    * coords_powers_[alpha_index_basic[i][2] - 1][1]
                    * pow2;
            }
            if (alpha_index_basic[i][3] != 0) {
                moment_ders(i, j, 2) += val * alpha_index_basic[i][3]
                    * pow0
                    * pow1
                    * coords_powers_[alpha_index_basic[i][3] - 1][2];
            }
        }
    }
    // Next: calculating non-elementary b_i
    for (int i = 0; i < alpha_index_times_count; i++) {
        double val0 = moment_vals[alpha_index_times[i][0]];
        double val1 = moment_vals[alpha_index_times[i][1]];
        int val2 = alpha_index_times[i][2];
        moment_vals[alpha_index_times[i][3]] += val2 * val0 * val1;

        for (int j = 0; j < nbh.count; j++) {
            for (int a = 0; a < 3; a++) {
                moment_ders(alpha_index_times[i][3], j, a) += val2 * (moment_ders(alpha_index_times[i][0], j, a) * val1 + val0 * moment_ders(alpha_index_times[i][1], j, a));
            }
        }
    }
    // Next: copying all b_i corresponding to scalars into separate arrays,
    // basis_vals and basis_ders
    basis_vals[0] = 1.0;  // setting the constant basis function

    if (basis_ders.size2 != nbh.count) // TODO: remove this check?
        basis_ders.resize(alpha_count, nbh.count, 3);

    if (nbh.count > 0)
        memset(&basis_ders(0, 0, 0), 0, 3 * nbh.count*sizeof(double));

    if (nbh.count > 0)
        for (int i = 0; i < alpha_scalar_moments; i++) {
            basis_vals[1 + i] = moment_vals[alpha_moment_mapping[i]];
            memcpy(&basis_ders(1 + i, 0, 0), &moment_ders(alpha_moment_mapping[i], 0, 0), 3 * nbh.count*sizeof(double));
        }
    else
        for (int i = 0; i < alpha_scalar_moments; i++) 
            basis_vals[1 + i] = moment_vals[alpha_moment_mapping[i]];
}

void MLMTPR::MemAlloc()
{
    cpu_cache_.state.reset(); // A load or species change may select a different graph.
    grad_cache_cfg_ = nullptr;
    int n = alpha_count - 1 + species_count;

    energy_cmpnts.resize(n);
    forces_cmpnts.reserve(n * 3);
    stress_cmpnts.resize(n,3,3);

    moment_vals.resize(alpha_moments_count);
    basis_vals.resize(alpha_count);
    site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	reg_vector.resize(alpha_scalar_moments+species_count); 			//resize the regularization vector
}

void MLMTPR::ReleaseBasis()
{
    delete[] alpha_moment_mapping;
    delete[] alpha_index_times;
    delete[] alpha_index_basic;
    delete p_RadialBasis;
    delete p_MagneticBasis;
    alpha_moment_mapping = nullptr;
    alpha_index_times = nullptr;
    alpha_index_basic = nullptr;
    p_RadialBasis = nullptr;
    p_MagneticBasis = nullptr;
}

MLMTPR::~MLMTPR()
{
    ReleaseBasis();
}

// Groups of mtpr_flat_gather from the terms of each destination, in order, and the destinations' dependency levels
// (0: no terms). Level by level, the destinations sorted by their number of terms are taken 4 at a time and summed in
// lockstep; when the 4 have different numbers of terms, the common part is one group and the rest of the longer ones
// follows in groups of fewer lanes, which load the partial sums stored by the previous group.
static void ArrangeFlatGather(const std::vector<std::vector<MtprChainTerm>>& terms, const std::vector<int>& level,
                              std::vector<int>& grp, std::vector<int>& dst, std::vector<MtprChainTerm>& out)
{
    const int levels = level.empty() ? 0 : *std::max_element(level.begin(), level.end());
    for (int lv = 1; lv <= levels; lv++) {
        std::vector<int> xs;
        for (int x = 0; x < (int)terms.size(); x++)
            if (level[x] == lv)
                xs.push_back(x);
        std::stable_sort(xs.begin(), xs.end(), [&](int a, int b) { return terms[a].size() > terms[b].size(); });
        for (size_t b = 0; b < xs.size(); b += 4) {
            const int lanes = (int)std::min<size_t>(4, xs.size() - b);
            int done = 0;                           // terms summed so far in each lane
            for (int L = lanes; L >= 1; L--) {      // the first L lanes have at least terms[xs[b + L - 1]].size() terms
                const int n = (int)terms[xs[b + L - 1]].size() - done;
                if (n == 0)
                    continue;
                grp.push_back(L | n << 3);
                for (int l = 0; l < L; l++)
                    dst.push_back(xs[b + l]);
                for (int k = 0; k < n; k++)
                    for (int l = 0; l < L; l++)
                        out.push_back(terms[xs[b + l]][done + k]);
                done += n;
            }
        }
    }
}

// alpha_index_times in the gather form of mtpr_flat_gather, for CalcSiteEnergyDersFlat. Each destination sums its terms
// in the order of the loops over alpha_index_times. The destinations are processed by dependency level (a level reads
// only sums of lower levels), so every value read must be complete before it is used: the chain must be ordered.
// Left empty (the loops are used) if it is not, if an index needs more than 16 bits or if a multiplicity is not exact
// in a float. The terms are stored as MtprChainTerm, or in the compact form (MLIP_FLAT_CHAIN=5, if there are at most
// 256 distinct multiplicities).
void MLMTPR::BuildFlatChain()
{
    flat_chain_ints_.clear();
    flat_chain_terms_.clear();
    flat_chain_pq_.clear();
    flat_chain_ci_.clear();
    flat_chain_ctab_.clear();
    for (int k = 0; k < 4; k++)
        flat_chain_n_[k] = 0;
    const char* env = getenv("MLIP_FLAT_CHAIN");    // 0: keep the loops, 5: compact terms (A/B tests)
    if (!chain_ordered_ || alpha_moments_count > 65536 || (env != nullptr && strcmp(env, "0") == 0))
        return;
    for (int i = 0; i < alpha_index_times_count; i++)
        if ((double)(float)alpha_index_times[i][2] != (double)alpha_index_times[i][2])
            return;

    const int nm = alpha_moments_count;
    std::vector<std::vector<MtprChainTerm>> fw(nm), bw(nm);
    std::vector<int> fw_level(nm, 0), bw_level(nm, 0);
    for (int i = 0; i < alpha_index_times_count; i++) {         // forward: i3 sums (c * m[i0]) * m[i1]
        const int i0 = alpha_index_times[i][0], i1 = alpha_index_times[i][1];
        const int c = alpha_index_times[i][2], i3 = alpha_index_times[i][3];
        fw[i3].push_back(MtprChainTerm{ (uint32_t)i0 | (uint32_t)i1 << 16, (float)c });
        fw_level[i3] = max(fw_level[i3], 1 + max(fw_level[i0], fw_level[i1]));
    }
    for (int i = alpha_index_times_count - 1; i >= 0; i--) {    // backward: i1 sums (d[i3] * c) * m[i0], then i0 sums (d[i3] * c) * m[i1]
        const int i0 = alpha_index_times[i][0], i1 = alpha_index_times[i][1];
        const int c = alpha_index_times[i][2], i3 = alpha_index_times[i][3];
        bw[i1].push_back(MtprChainTerm{ (uint32_t)i3 | (uint32_t)i0 << 16, (float)c });
        bw[i0].push_back(MtprChainTerm{ (uint32_t)i3 | (uint32_t)i1 << 16, (float)c });
        bw_level[i1] = max(bw_level[i1], 1 + bw_level[i3]);
        bw_level[i0] = max(bw_level[i0], 1 + bw_level[i3]);
    }

    std::vector<int> fw_grp, fw_dst, bw_grp, bw_dst;
    std::vector<MtprChainTerm> bw_terms;
    ArrangeFlatGather(fw, fw_level, fw_grp, fw_dst, flat_chain_terms_);
    ArrangeFlatGather(bw, bw_level, bw_grp, bw_dst, bw_terms);
    flat_chain_n_[0] = (int)fw_grp.size();
    flat_chain_n_[1] = (int)fw_dst.size();
    flat_chain_n_[2] = (int)flat_chain_terms_.size();
    flat_chain_n_[3] = (int)bw_grp.size();
    for (const std::vector<int>* v : { &fw_grp, &fw_dst, &bw_grp, &bw_dst })
        flat_chain_ints_.insert(flat_chain_ints_.end(), v->begin(), v->end());
    flat_chain_terms_.insert(flat_chain_terms_.end(), bw_terms.begin(), bw_terms.end());

    if (env != nullptr && strcmp(env, "5") == 0) {
        std::vector<double> ctab;
        for (const MtprChainTerm& t : flat_chain_terms_)
            if (std::find(ctab.begin(), ctab.end(), (double)t.c) == ctab.end())
                ctab.push_back(t.c);
        if (ctab.size() <= 256) {
            for (const MtprChainTerm& t : flat_chain_terms_) {
                flat_chain_pq_.push_back(t.pq);
                flat_chain_ci_.push_back((uint8_t)(std::find(ctab.begin(), ctab.end(), (double)t.c) - ctab.begin()));
            }
            flat_chain_ctab_ = ctab;
            std::vector<MtprChainTerm>().swap(flat_chain_terms_);
        }
    }
}

// Opt-in precision for CPU inference; unsupported settings must not silently run in FP64.
void MLMTPR::SetInferencePrecision(const std::string& precision)
{
    int mode = 0;
    if (precision == "p32e") mode = 1;
    else if (precision == "m2") mode = 2;
    else if (precision == "32") mode = 3;
    else if (precision != "64")
        ERROR("MLIP_FLAT_PREC must be 64, 32, p32e or m2");
    if (mode) {
        MtprFlatPot p;
        std::vector<int> aib, ait, amm;
        if (!fast_site_energy || !GetFlatPot(p, aib, ait, amm))
            ERROR("Mixed precision requires the non-magnetic RBChebyshev[_repuls] CPU fast path");
    }
    inference_precision_ = mode;
    grad_cache_cfg_ = nullptr;
}

// Distinct (degree, radial function) pairs, grouped by degree. Repeated
// powers with different Cartesian exponents share the same two columns.
void MLMTPR::BuildFlatPlan()
{
    auto key = [&](int i) {
        const int* a = alpha_index_basic[i];
        return std::make_pair(a[1] + a[2] + a[3], a[0]);
    };
    std::vector<std::pair<int, int>> entries;
    for (int i = 0; i < alpha_index_basic_count; ++i) entries.push_back(key(i));
    std::sort(entries.begin(), entries.end());
    entries.erase(std::unique(entries.begin(), entries.end()), entries.end());

    const int powers = entries.empty() ? 1 : entries.back().first + 1;
    flat_offsets_.assign(powers + 1, 0);
    flat_mus_.clear();
    for (const auto& entry : entries) {
        ++flat_offsets_[entry.first + 1];
        flat_mus_.push_back(entry.second);
    }
    for (int k = 1; k <= powers; ++k) flat_offsets_[k] += flat_offsets_[k - 1];

    flat_slots_.resize(alpha_index_basic_count);
    for (int i = 0; i < alpha_index_basic_count; ++i)
        flat_slots_[i] = int(std::lower_bound(entries.begin(), entries.end(), key(i)) - entries.begin());
}

bool MLMTPR::FlatView(MtprFlatPot& P)
{
    if (mbasis_size != 1) return false;
    const std::string rb_type = p_RadialBasis->GetRBTypeString();
    if (rb_type != "RBChebyshev" && rb_type != "RBChebyshev_repuls") return false;

    P.coeffs = regression_coeffs.data();
    P.aib = alpha_index_basic_count ? alpha_index_basic[0] : nullptr;
    P.ait = alpha_index_times_count ? alpha_index_times[0] : nullptr;
    P.amm = alpha_moment_mapping;
    P.Rsize = Rsize();
    P.C = species_count;
    P.K = radial_func_count;
    P.R = p_RadialBasis->size;
    P.aib_count = alpha_index_basic_count;
    P.ait_count = alpha_index_times_count;
    P.alpha_scalar_moments = alpha_scalar_moments;
    P.alpha_moments_count = alpha_moments_count;
    P.max_aib_pow = int(flat_offsets_.size()) - 1;
    P.scaling = scaling;
    P.rb_min = p_RadialBasis->min_val;
    P.rb_max = p_RadialBasis->max_val;
    P.rb_scaling = p_RadialBasis->scaling;
    P.repuls = rb_type == "RBChebyshev_repuls";
    return true;
}

MtprFlatChain MLMTPR::FlatChain() const
{
    if (flat_chain_ints_.empty()) return {};
    const int* ci = flat_chain_ints_.data();
    const int* n = flat_chain_n_;
    const bool compact = flat_chain_terms_.empty();
    const MtprChainTerm* t = compact ? nullptr : flat_chain_terms_.data();
    const uint32_t* pq = compact ? flat_chain_pq_.data() : nullptr;
    const uint8_t* cx = compact ? flat_chain_ci_.data() : nullptr;
    const double* ct = flat_chain_ctab_.data();
    const int* bw = ci + n[0] + n[1];
    return {{ci, ci + n[0], t, pq, cx, ct, n[0]},
            {bw, bw + n[3], compact ? nullptr : t + n[2],
             compact ? pq + n[2] : nullptr, compact ? cx + n[2] : nullptr, ct, n[3]}};
}

MtprFlatSite MLMTPR::BindFlatSite(const Neighborhood& nbh, const MtprFlatPot& P, const MtprFlatPlan& plan,
                                   bool grade, FlatWork& work, MtprFlatScratch& S)
{
    // Round the base to 64 bytes. All columns and both radial work arrays
    // have a multiple of four doubles, even for an odd basis or list size.
    const int count = nbh.count;
    const size_t m = mtpr_flat_stride(count);
    // Provide room for four lanes even if the build selects AVX at runtime.
    const size_t rb = size_t(4)*P.R;
    const size_t columns = 7 + mtpr_flat_nbr_scratch(P, &plan) + (grade ? P.R + P.max_aib_pow : 0);
    const size_t total = 8 + 2*rb + columns*m;
    if (work.storage.size() < total) work.storage.resize(total);
    if (work.types.size() < m) work.types.resize(m);
    double* const ptr = work.storage.data();
    S.rb_vals = ptr + (8 - (uintptr_t(ptr) / sizeof(double)) % 8) % 8;
    S.rb_ders = S.rb_vals + rb;
    S.moment_vals = moment_vals.data();
    S.se_ders = site_energy_ders_wrt_moments_.data();
    double* vx = S.rb_ders + rb;
    double* vy = vx + m;
    double* vz = vy + m;
    double* dists = vx + 6*m;
    S.nbr = dists + m;
    const int center = type_from_atomic_number(nbh.my_type);
    for (int j = 0; j < count; ++j) {
        vx[j] = nbh.vecs[j][0];
        vy[j] = nbh.vecs[j][1];
        vz[j] = nbh.vecs[j][2];
        dists[j] = nbh.dists[j];
        work.types[j] = type_from_atomic_number(nbh.types[j]);
    }
    // Duplicate valid inputs only in the unused SIMD lanes. A site with
    // no neighbors has zero lanes, so the first entry is never accessed.
    for (size_t j = count; j < m; ++j) {
        vx[j] = vx[0];
        vy[j] = vy[0];
        vz[j] = vz[0];
        dists[j] = dists[0];
        work.types[j] = work.types[0];
    }
    return {count, center, vx, vy, vz, dists, work.types.data(), vx + 3*m, vx + 4*m, vx + 5*m};
}

bool MLMTPR::CalcSiteEnergyDersFlat(const Neighborhood& nbh, double* gradient)
{
    MtprFlatPot P;
    if (cfg_magnetic_basis_val.size2 > 1 || !FlatView(P)) return false;
    const MtprFlatPlan plan = FlatPlan();
    MtprFlatScratch S;
    const MtprFlatSite site = BindFlatSite(nbh, P, plan, gradient != nullptr, flat_work_, S);
    const MtprFlatChain chain = FlatChain();
    const MtprFlatChain* ch = flat_chain_ints_.empty() ? nullptr : &chain;
    const int count = site.count;
    if (gradient)
        mtpr_flat_site<true, true>(P, S, count, site.center, site.vx, site.vy, site.vz, site.dists, site.types,
                             &buff_site_energy_, site.gx, site.gy, site.gz, ch, gradient, &plan);
    else if (inference_precision_ == 1)
        mtpr_flat_site_prec<MtprPrecP32e>(P, precision_p32e_, count, site.center,
            site.vx, site.vy, site.vz, site.dists, site.types, &buff_site_energy_, site.gx, site.gy, site.gz);
    else if (inference_precision_ == 2)
        mtpr_flat_site_prec<MtprPrecM2>(P, precision_m2_, count, site.center,
            site.vx, site.vy, site.vz, site.dists, site.types, &buff_site_energy_, site.gx, site.gy, site.gz);
    else if (inference_precision_ == 3)
        mtpr_flat_site_prec<MtprPrecP32>(P, precision_p32_, count, site.center,
            site.vx, site.vy, site.vz, site.dists, site.types, &buff_site_energy_, site.gx, site.gy, site.gz);
    else
        mtpr_flat_site<false, true>(P, S, count, site.center, site.vx, site.vy, site.vz, site.dists, site.types,
                       &buff_site_energy_, site.gx, site.gy, site.gz, ch, nullptr, &plan);

    buff_site_energy_ders_.resize(count);
    for (int j = 0; j < count; j++)
        buff_site_energy_ders_[j] = Vector3(site.gx[j], site.gy[j], site.gz[j]);

    buff_se_ders_wrt_magmom_neigh_.assign(count, 0.0);
    buff_se_ders_wrt_magmom_central_ = 0;

    if (grad_cache_fill_) {
        const int s = nbh.my_ind;
        if (s >= 0 && s < (int)grad_cache_count_.size()) {
            double* c = &grad_cache_[(size_t)s * 2 * alpha_moments_count];
            memcpy(c, S.moment_vals, alpha_moments_count * sizeof(double));
            memcpy(c + alpha_moments_count, S.se_ders, alpha_moments_count * sizeof(double));
            grad_cache_count_[s] = count;
            grad_cache_nbhs_[s] = nbh;
        }
    }

    return true;
}

bool MLMTPR::GetFlatPot(MtprFlatPot& P, std::vector<int>& aib, std::vector<int>& ait, std::vector<int>& amm)
{
    if (!FlatView(P)) return false;

    aib.resize(4 * alpha_index_basic_count);
    for (int i = 0; i < alpha_index_basic_count; i++)
        for (int k = 0; k < 4; k++) aib[i*4 + k] = alpha_index_basic[i][k];
    ait.resize(4 * alpha_index_times_count);
    for (int i = 0; i < alpha_index_times_count; i++)
        for (int k = 0; k < 4; k++) ait[i*4 + k] = alpha_index_times[i][k];
    amm.assign(alpha_moment_mapping, alpha_moment_mapping + alpha_scalar_moments);

    P.aib = aib.data();
    P.ait = ait.data();
    P.amm = amm.data();
    return true;
}

// Compare actual inputs rather than hashes: coefficients, basis parameters and neighborhoods
// are publicly mutable, and cache reuse must never turn such edits into a stale gradient.
bool MLMTPR::GradCacheModelState(std::vector<int>& ints, std::vector<double>& doubles)
{
    const std::string rb_type = p_RadialBasis->GetRBTypeString();
    if (mbasis_size != 1 || (rb_type != "RBChebyshev" && rb_type != "RBChebyshev_repuls"))
        return false;
    ints = {species_count, radial_func_count, p_RadialBasis->size, mbasis_size,
            alpha_moments_count, alpha_index_basic_count, alpha_index_times_count,
            alpha_scalar_moments, rb_type == "RBChebyshev_repuls" ? 1 : 0};
    ints.insert(ints.end(), atomic_numbers.begin(), atomic_numbers.end());
    for (int i = 0; i < alpha_index_basic_count; ++i)
        ints.insert(ints.end(), alpha_index_basic[i], alpha_index_basic[i] + 4);
    for (int i = 0; i < alpha_index_times_count; ++i)
        ints.insert(ints.end(), alpha_index_times[i], alpha_index_times[i] + 4);
    ints.insert(ints.end(), alpha_moment_mapping, alpha_moment_mapping + alpha_scalar_moments);
    doubles = {scaling, p_RadialBasis->min_val, p_RadialBasis->max_val, p_RadialBasis->scaling};
    doubles.insert(doubles.end(), regression_coeffs.begin(), regression_coeffs.end());
    return true;
}

template <class T>
static bool GradCacheSameValues(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

static bool GradCacheSameNeighborhood(const Neighborhood& a, const Neighborhood& b)
{
    if (a.count != b.count || a.my_type != b.my_type || a.my_ind != b.my_ind ||
        a.inds != b.inds || a.types != b.types || !GradCacheSameValues(a.dists, b.dists) ||
        a.vecs.size() != b.vecs.size())
        return false;
    // Compare components, without depending on Vector3's object representation.
    for (size_t j = 0; j < a.vecs.size(); ++j)
        for (int k = 0; k < 3; ++k)
            if (memcmp(&a.vecs[j][k], &b.vecs[j][k], sizeof(double)) != 0)
                return false;
    return true;
}

void MLMTPR::CalcEFSForGrad(Configuration& cfg)
{
    if (MixedPrecisionInference()) ERROR("Mixed precision is inference-only; training requires FP64");
    grad_cache_cfg_ = nullptr;
    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    const size_t sites = cfg.nbhs.size();
    grad_cache_.resize(sites * 2 * alpha_moments_count);
    grad_cache_count_.assign(sites, -1);
    grad_cache_nbhs_.resize(sites);
    grad_cache_cfg_ = GradCacheModelState(grad_cache_model_ints_, grad_cache_model_doubles_) ? &cfg : nullptr;

    grad_cache_fill_ = (grad_cache_cfg_ != nullptr);
    try {
        CalcEFS(cfg);
    } catch (...) {
        grad_cache_fill_ = false;
        grad_cache_cfg_ = nullptr;
        throw;
    }
    grad_cache_fill_ = false;
}

void MLMTPR::CalcEFSAndEnergyGrad(Configuration& cfg, std::vector<double>& gradient)
{
    // Limit the extra per-site snapshots on large configurations. Use the
    // normal two passes if either the moments or the neighbor copy is large.
    if (cfg.nbh_cutoff != CutOff()) cfg.InitNbhs(CutOff());
    size_t pairs = 0;
    for (const auto& nbh : cfg.nbhs) pairs += nbh.count;
    if (!fast_site_energy || mbasis_size != 1 || MixedPrecisionInference() ||
        alpha_moments_count <= 0 || cfg.nbhs.size() > (size_t(8) << 20) / alpha_moments_count ||
        pairs > (size_t(1) << 20)) {
        CalcEFS(cfg);
        CalcEnergyGrad(cfg, gradient);
        return;
    }

    // The configuration and model stay local to this pair of calls. As
    // usual, the site loop still verifies each neighborhood before reuse.
    CalcEFSForGrad(cfg);
    grad_training_ = true;
    grad_cache_use_ = grad_cache_cfg_ == &cfg;
    try {
        AnyLocalMLIP::CalcEnergyGrad(cfg, gradient);
    } catch (...) {
        grad_training_ = grad_cache_use_ = false;
        grad_cache_cfg_ = nullptr;
        throw;
    }
    grad_training_ = grad_cache_use_ = false;
    grad_cache_cfg_ = nullptr;
}

void MLMTPR::AccumulateEFSCombinationGrad(Configuration& cfg,
                                          double ene_weight,
                                          const std::vector<Vector3>& frc_weights,
                                          const Matrix3& str_weights,
                                          Array1D& out_grads_accumulator)
{
    // the cache serves this call only
    grad_training_ = true;
    grad_cache_use_ = (grad_cache_cfg_ == &cfg && grad_cache_count_.size() == cfg.nbhs.size());
    if (grad_cache_use_) {
        std::vector<int> ints;
        std::vector<double> doubles;
        grad_cache_use_ = GradCacheModelState(ints, doubles) && ints == grad_cache_model_ints_ &&
                          GradCacheSameValues(doubles, grad_cache_model_doubles_);
    }
    try {
        AnyLocalMLIP::AccumulateEFSCombinationGrad(cfg, ene_weight, frc_weights, str_weights, out_grads_accumulator);
    } catch (...) {
        grad_training_ = grad_cache_use_ = false;
        grad_cache_cfg_ = nullptr;
        throw;
    }
    grad_training_ = grad_cache_use_ = false;
    grad_cache_cfg_ = nullptr;
}

void MLMTPR::CalcSiteEnergyDers(const Neighborhood& nbh)
{
    if (fast_site_energy && CalcSiteEnergyDersFlat(nbh))
        return;
    if (MixedPrecisionInference())
        ERROR("Mixed-precision inference cannot fall back to the general FP64 evaluator");

    bool magmom_treating = (cfg_magnetic_basis_val.size2 > 1); // switches off magnetic staff if false

    buff_site_energy_ = 0.0;
    buff_site_energy_ders_.resize(nbh.count);
    FillWithZero(buff_site_energy_ders_);
    buff_se_ders_wrt_magmom_neigh_.resize(nbh.count);
    FillWithZero(buff_se_ders_wrt_magmom_neigh_);
    buff_se_ders_wrt_magmom_central_ = 0;

    int C = species_count;                      //number of different species in current potential
    int K = radial_func_count;                  //number of radial functions in current potential
    int R = p_RadialBasis->size;                //number of Chebyshev polynomials constituting one radial function
    int M = mbasis_size;                        //size of magnetic basis size

    if (nbh.count != moment_jacobian_.size2)
        moment_jacobian_.resize(alpha_index_basic_count, nbh.count, 3);

    std::fill(moment_vals.begin(),moment_vals.end(),0);
    moment_jacobian_.set(0);

    moment_jacobian_wrt_magmom_neigh.resize(alpha_index_basic_count, nbh.count);
    moment_jacobian_wrt_magmom_neigh.set(0);
    moment_jacobian_wrt_magmom_central.resize(alpha_index_basic_count);
    FillWithZero(moment_jacobian_wrt_magmom_central);

    // max_alpha_index_basic calculation
    int max_alpha_index_basic = 0;
    for (int i = 0; i < alpha_index_basic_count; i++)
        max_alpha_index_basic = max(max_alpha_index_basic,
            alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3]);
    max_alpha_index_basic++;
    dist_powers_.resize(max_alpha_index_basic);
    coords_powers_.resize(max_alpha_index_basic);

    int type_central = type_from_atomic_number(nbh.my_type);   //type_from_atomic_number() function is used here and everywhere in the mtpr.cpp to provide compatibility with absolute atomic numeration

    if (type_central>=species_count)
            throw MlipException("Too few species count in the MTP potential!");

    for (int j = 0; j < nbh.count; j++) {
        const Vector3& NeighbVect_j = nbh.vecs[j];

        // calculates vals and ders for j-th atom in the neighborhood
        p_RadialBasis->CalcDers(nbh.dists[j]);
        for (int xi = 0; xi < p_RadialBasis->size; xi++)
            p_RadialBasis->vals[xi] *= scaling;
        for (int xi = 0; xi < p_RadialBasis->size; xi++)
            p_RadialBasis->ders[xi] *= scaling;

        dist_powers_[0] = 1;
        coords_powers_[0] = Vector3(1, 1, 1);
        for (int k = 1; k < max_alpha_index_basic; k++) {
            dist_powers_[k] = dist_powers_[k - 1] * nbh.dists[j];
            for (int a = 0; a < 3; a++)
                coords_powers_[k][a] = coords_powers_[k - 1][a] * NeighbVect_j[a];
        }

        int type_outer = type_from_atomic_number(nbh.types[j]);

        if (type_outer>=species_count)
            throw MlipException("Too few species count in the MTP potential!");

        for (int i = 0; i < alpha_index_basic_count; i++) {

            double val = 0, der = 0;
            double der_magmom_neigh = 0;
            double der_magmom_central = 0;
            
            int mu = alpha_index_basic[i][0];

            for (int ii = 0; ii < M; ii++) {
                for (int jj = 0; jj < M; jj++) 
                { 
                    double mag_val_mag_val, mag_val_mag_der_neigh, mag_val_mag_der_centr;
                    if (magmom_treating)
                    {
                        mag_val_mag_val = cfg_magnetic_basis_val(nbh.my_ind, ii) *
                                          cfg_magnetic_basis_val(nbh.inds[j], jj);
                        mag_val_mag_der_neigh = cfg_magnetic_basis_val(nbh.my_ind, ii) * 
                                                cfg_magnetic_basis_der(nbh.inds[j], jj);
                        mag_val_mag_der_centr = cfg_magnetic_basis_der(nbh.my_ind, ii) * 
                                                cfg_magnetic_basis_val(nbh.inds[j], jj);
                    }
                    else
                    {
                        mag_val_mag_val = 1.0;
                        mag_val_mag_der_neigh = 0.0;
                        mag_val_mag_der_centr = 0.0;
                    }

                    for (int xi = 0; xi < R; xi++)
                    {
                        int idx = (type_central*C + type_outer)*K*R*M*M + (mu * R + xi)*M*M + ii*M + jj;
                        val += regression_coeffs[idx] * p_RadialBasis->vals[xi] * mag_val_mag_val;
                        der += regression_coeffs[idx] * p_RadialBasis->ders[xi] * mag_val_mag_val;
                        der_magmom_neigh += regression_coeffs[idx] * p_RadialBasis->vals[xi] * mag_val_mag_der_neigh;
                        der_magmom_central += regression_coeffs[idx] * p_RadialBasis->vals[xi] * mag_val_mag_der_centr;
                    }
                }
            }

            int k = alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3];
            double powk = 1.0 / dist_powers_[k];
            val *= powk;
            der = der * powk - k * val / nbh.dists[j];

            double pow0 = coords_powers_[alpha_index_basic[i][1]][0];
            double pow1 = coords_powers_[alpha_index_basic[i][2]][1];
            double pow2 = coords_powers_[alpha_index_basic[i][3]][2];

            double mult0 = pow0*pow1*pow2;

            moment_vals[i] += val * mult0;
            mult0 *= der / nbh.dists[j];
            moment_jacobian_(i, j, 0) += mult0 * NeighbVect_j[0];
            moment_jacobian_(i, j, 1) += mult0 * NeighbVect_j[1];
            moment_jacobian_(i, j, 2) += mult0 * NeighbVect_j[2];

            moment_jacobian_wrt_magmom_neigh(i, j) += pow0 * pow1 * pow2 * powk * der_magmom_neigh;
            moment_jacobian_wrt_magmom_central[i] += pow0 * pow1 * pow2 * powk * der_magmom_central;

            if (alpha_index_basic[i][1] != 0) {
                moment_jacobian_(i, j, 0) += val * alpha_index_basic[i][1]
                    * coords_powers_[alpha_index_basic[i][1] - 1][0]
                    * pow1
                    * pow2;
            }
            if (alpha_index_basic[i][2] != 0) {
                moment_jacobian_(i, j, 1) += val * alpha_index_basic[i][2]
                    * pow0
                    * coords_powers_[alpha_index_basic[i][2] - 1][1]
                    * pow2;
            }
            if (alpha_index_basic[i][3] != 0) {
                moment_jacobian_(i, j, 2) += val * alpha_index_basic[i][3]
                    * pow0
                    * pow1
                    * coords_powers_[alpha_index_basic[i][3] - 1][2];
            }
        }

        //Repulsive term. Creates an artificial force (and energy) contribution moving the atoms towards mindist, if they stay closer. 
        if (p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls")
        if (nbh.dists[j] < p_RadialBasis->min_val)
        {
            double multiplier = 10000;
            buff_site_energy_ += multiplier*(exp(-10*(nbh.dists[j]-1)) - exp(-10*(p_RadialBasis->min_val-1)));
            for (int a = 0; a < 3; a++)
                buff_site_energy_ders_[j][a] += -10 * multiplier*(exp(-10 * (nbh.dists[j] - 1))/ nbh.dists[j])*nbh.vecs[j][a];
        }
    }

    // Next: calculating non-elementary b_i
    for (int i = 0; i < alpha_index_times_count; i++) {
        double val0 = moment_vals[alpha_index_times[i][0]];
        double val1 = moment_vals[alpha_index_times[i][1]];
        int val2 = alpha_index_times[i][2];
        moment_vals[alpha_index_times[i][3]] += val2 * val0 * val1;
    }

    // convolving with coefficients
    buff_site_energy_ += linear_coeffs(type_central);

    for (int i = 0; i < alpha_scalar_moments; i++)
        buff_site_energy_ += linear_coeffs(species_count + i) * moment_vals[alpha_moment_mapping[i]];

    //if (wgt_eqtn_forces != 0) //!!! CHECK IT!!!
    {
        // Backpropagation starts

        // Backpropagation step 1: site energy derivative is the corresponding linear combination
        memset(&site_energy_ders_wrt_moments_[0], 0, alpha_moments_count * sizeof(site_energy_ders_wrt_moments_[0]));

        for (int i = 0; i < alpha_scalar_moments; i++)
            site_energy_ders_wrt_moments_[alpha_moment_mapping[i]] = linear_coeffs(species_count + i);

        // Backpropagation step 2: expressing through basic moments:
        for (int i = alpha_index_times_count - 1; i >= 0; i--) {
            double val0 = moment_vals[alpha_index_times[i][0]];
            double val1 = moment_vals[alpha_index_times[i][1]];
            int val2 = alpha_index_times[i][2];

            site_energy_ders_wrt_moments_[alpha_index_times[i][1]] +=
                site_energy_ders_wrt_moments_[alpha_index_times[i][3]]
                * val2 * val0;
            site_energy_ders_wrt_moments_[alpha_index_times[i][0]] +=
                site_energy_ders_wrt_moments_[alpha_index_times[i][3]]
                * val2 * val1;
        }

        // Backpropagation step 3: multiply by the Jacobian:
        for (int i = 0; i < alpha_index_basic_count; i++) {
            for (int j = 0; j < nbh.count; j++) {
                for (int a = 0; a < 3; a++)
                    buff_site_energy_ders_[j][a] += site_energy_ders_wrt_moments_[i] * moment_jacobian_(i, j, a);
                buff_se_ders_wrt_magmom_neigh_[j] += site_energy_ders_wrt_moments_[i] * moment_jacobian_wrt_magmom_neigh(i, j);
           }
           buff_se_ders_wrt_magmom_central_ += site_energy_ders_wrt_moments_[i] * moment_jacobian_wrt_magmom_central[i];
        }
    }
}

// Gradient of se_weight * site_energy + sum_j (se_ders_weights[j], site_energy_ders[j]) w.r.t. the
// coefficients for a non-magnetic MTP. Mathematically the same as the general loop of
// AccumulateCombinationGrad below, with the sums regrouped: the general loop keeps, for every basic
// moment, its derivatives w.r.t. all radial coefficients (a neighbors x basic moments x radial basis
// size amount of work) and contracts them with the backpropagated derivatives at the end. Here the
// backpropagation is done first (after a pass over the neighbors that gives the moments), a second pass
// contracts the basic moments with it into a few numbers per neighbor and radial function, and only
// those are multiplied by the radial basis functions. The order of summation differs from the general
// loop, so the results agree up to round-off, not bit for bit.
// All per-neighbor quantities are stored as columns over the neighbors (as in mtpr_flat_core.h), so the
// inner loops run over contiguous arrays.
// Loops over the neighbors of AccumulateCombinationGradFlat for one basic moment, with the zero
// coordinate powers (X, Y, Z: ax, ay, az != 0) resolved at compile time. Each computes the same
// expressions, in the same order, as the separate loops they replace.

// pass 1: the weighted position derivative of the basic moment, per neighbor
template <bool X, bool Y, bool Z>
static void GradPass1Loop(int count, double ax, double ay, double az,
                          const double* __restrict__ val, const double* __restrict__ dod,
                          const double* __restrict__ p0, const double* __restrict__ p1, const double* __restrict__ p2,
                          const double* __restrict__ qx, const double* __restrict__ qy, const double* __restrict__ qz,
                          const double* __restrict__ wv, const double* __restrict__ wx,
                          const double* __restrict__ wy, const double* __restrict__ wz,
                          double* __restrict__ t)
{
    for (int j = 0; j < count; j++) {
        double s = p0[j] * p1[j] * p2[j] * dod[j] * wv[j];
        if (X) s += val[j] * ax * qx[j] * p1[j] * p2[j] * wx[j];
        if (Y) s += val[j] * ay * p0[j] * qy[j] * p2[j] * wy[j];
        if (Z) s += val[j] * az * p0[j] * p1[j] * qz[j] * wz[j];
        t[j] = s;
    }
}

// pass 2 in training with force/stress weights: the contractions acc0..acc3
template <bool X, bool Y, bool Z>
static void GradPass2Loop(int count, double ax, double ay, double az, double dm, double sd, double sdk,
                          const double* __restrict__ ip,
                          const double* __restrict__ p0, const double* __restrict__ p1, const double* __restrict__ p2,
                          const double* __restrict__ qx, const double* __restrict__ qy, const double* __restrict__ qz,
                          const double* __restrict__ wx, const double* __restrict__ wy, const double* __restrict__ wz,
                          double* __restrict__ a0, double* __restrict__ a1,
                          double* __restrict__ a2, double* __restrict__ a3)
{
    for (int j = 0; j < count; j++) {
        const double P = p0[j] * p1[j] * p2[j];
        const double dPx = X ? ax * qx[j] * p1[j] * p2[j] : 0.0;
        const double dPy = Y ? ay * p0[j] * qy[j] * p2[j] : 0.0;
        const double dPz = Z ? az * p0[j] * p1[j] * qz[j] : 0.0;
        a0[j] += dm * (ip[j] * P);
        const double e = ip[j] * P;
        a1[j] += sd * e;
        a2[j] += sdk * e;
        a3[j] += sd * ip[j] * (wx[j] * dPx + wy[j] * dPy + wz[j] * dPz);
    }
}

typedef void (*GradPass1Fn)(int, double, double, double, const double*, const double*,
                            const double*, const double*, const double*, const double*, const double*, const double*,
                            const double*, const double*, const double*, const double*, double*);
typedef void (*GradPass2Fn)(int, double, double, double, double, double, double, const double*,
                            const double*, const double*, const double*, const double*, const double*, const double*,
                            const double*, const double*, const double*, double*, double*, double*, double*);
// indexed by 4*(ax != 0) + 2*(ay != 0) + (az != 0)
static const GradPass1Fn grad_pass1_loops[8] = {
    GradPass1Loop<false, false, false>, GradPass1Loop<false, false, true>,
    GradPass1Loop<false, true,  false>, GradPass1Loop<false, true,  true>,
    GradPass1Loop<true,  false, false>, GradPass1Loop<true,  false, true>,
    GradPass1Loop<true,  true,  false>, GradPass1Loop<true,  true,  true> };
static const GradPass2Fn grad_pass2_loops[8] = {
    GradPass2Loop<false, false, false>, GradPass2Loop<false, false, true>,
    GradPass2Loop<false, true,  false>, GradPass2Loop<false, true,  true>,
    GradPass2Loop<true,  false, false>, GradPass2Loop<true,  false, true>,
    GradPass2Loop<true,  true,  false>, GradPass2Loop<true,  true,  true> };

bool MLMTPR::AccumulateCombinationGradFlat(const Neighborhood& nbh,
                                           std::vector<double>& out_grad_accumulator,
                                           const double se_weight,
                                           const Vector3* se_ders_weights)
{
    if (mbasis_size != 1 || cfg_magnetic_basis_val.size2 > 1)
        return false;

    const int C = species_count;
    const int K = radial_func_count;
    const int R = p_RadialBasis->size;
    const int count = nbh.count;
    const size_t n = (size_t)count;
    const int amc = alpha_moments_count;
    const int coeff_count = C*C*R*K;
    const bool wts = (se_ders_weights != nullptr);
    const bool training = grad_training_;                   // the caller needs neither the site energy nor its derivatives

    // moments and their site energy derivatives kept by CalcEFSForGrad, bit-identical to what is computed below
    const double* cached = nullptr;
    if (grad_cache_use_) {
        const int s = nbh.my_ind;
        if (s >= 0 && s < (int)grad_cache_count_.size() && grad_cache_count_[s] == count &&
            GradCacheSameNeighborhood(grad_cache_nbhs_[s], nbh))
            cached = &grad_cache_[(size_t)s * 2 * amc];
    }

    int max_pow = 0;
    for (int i = 0; i < alpha_index_basic_count; i++)
        max_pow = max(max_pow, alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3]);
    max_pow++;

    out_grad_accumulator.resize(CoeffCount());
    buff_site_energy_ = 0.0;
    buff_site_energy_ders_.resize(count);

    // work arrays, columns over the neighbors unless noted
    const size_t n_cols = 2 * (size_t)R             // radial basis values and derivatives [j*R + xi]
                        + 3 * (size_t)max_pow       // powers of the coordinates [(a*max_pow + k)*n + j]
                        + (size_t)max_pow           // 1 / dist^k [k*n + j]
                        + 2 * (size_t)K * max_pow   // radial part per (mu, k): value and derivative / dist
                        + 2 * (size_t)K             // radial functions and their derivatives [(mu*2 + {0, 1})*n + j]
                        + 4 * (size_t)K             // per (mu): the contracted sums of pass 2
                        + 16;                       // vecs, weights, ders, 1/dist, (w, v), temporaries
    grad_scratch_.resize(n_cols * n + 2 * (size_t)amc);
    if ((int)flat_work_.types.size() < count)
        flat_work_.types.resize(count);

    double* const rv   = grad_scratch_.data();
    double* const rd   = rv + (size_t)R * n;
    double* const cpow = rd + (size_t)R * n;
    double* const ipk  = cpow + 3 * (size_t)max_pow * n;
    double* const rad  = ipk + (size_t)max_pow * n;
    double* const rsum = rad + 2 * (size_t)K * max_pow * n;
    double* const acc  = rsum + 2 * (size_t)K * n;              // [(mu*4 + {0..3})*n + j]
    double* const vx = acc + 4 * (size_t)K * n;
    double* const vy = vx + n;
    double* const vz = vy + n;
    double* const wx = vz + n;
    double* const wy = wx + n;
    double* const wz = wy + n;
    double* const gx = wz + n;
    double* const gy = gx + n;
    double* const gz = gy + n;
    double* const invd = gz + n;
    double* const wv = invd + n;                                // (weight, vec)
    double* const tP = wv + n;                                  // product of the coordinate powers
    double* const tA = tP + n;
    double* const tB = tA + n;
    double* const tC = tB + n;
    double* const tD = tC + n;
    double* const dloss_dsenders = tD + n;                      // [amc]
    double* const dloss_dmom = dloss_dsenders + amc;            // [amc]

    const int type_central = type_from_atomic_number(nbh.my_type);
    const bool repuls = (p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls");

    for (size_t t = 0; t < 4 * (size_t)K * n; t++) acc[t] = 0.0;

    // ---- tables ----
    for (int j = 0; j < count; j++) {
        const double d = nbh.dists[j];
        const double v0 = nbh.vecs[j][0], v1 = nbh.vecs[j][1], v2 = nbh.vecs[j][2];
        const double id = 1.0 / d;
        vx[j] = v0; vy[j] = v1; vz[j] = v2;
        invd[j] = id;
        gx[j] = 0.0; gy[j] = 0.0; gz[j] = 0.0;
        if (wts) {
            wx[j] = se_ders_weights[j][0];
            wy[j] = se_ders_weights[j][1];
            wz[j] = se_ders_weights[j][2];
            wv[j] = wx[j]*v0 + wy[j]*v1 + wz[j]*v2;
        }

        p_RadialBasis->CalcDers(d);
        for (int xi = 0; xi < R; xi++) {
            rv[(size_t)j*R + xi] = p_RadialBasis->vals[xi] * scaling;
            rd[(size_t)j*R + xi] = p_RadialBasis->ders[xi] * scaling;
        }

        double c0 = 1.0, c1 = 1.0, c2 = 1.0;
        for (int k = 0; k < max_pow; k++) {
            cpow[(0*max_pow + k)*n + j] = c0;
            cpow[(1*max_pow + k)*n + j] = c1;
            cpow[(2*max_pow + k)*n + j] = c2;
            c0 *= v0; c1 *= v1; c2 *= v2;
        }

        const int type_outer = flat_work_.types[j] = type_from_atomic_number(nbh.types[j]);
        const double* cf = &regression_coeffs[(type_central*C + type_outer)*K*R];
        for (int mu = 0; mu < K; mu++) {
            double f = 0.0, g = 0.0;
            for (int xi = 0; xi < R; xi++) {
                f += cf[mu*R + xi] * rv[(size_t)j*R + xi];
                g += cf[mu*R + xi] * rd[(size_t)j*R + xi];
            }
            rsum[(mu*2 + 0)*n + j] = f;
            rsum[(mu*2 + 1)*n + j] = g;
        }

        //Repulsive term. Creates an artificial force (and energy) contribution moving the atoms towards mindist, if they stay closer.
        if (repuls && d < p_RadialBasis->min_val)
        {
            double multiplier = 10000;
            buff_site_energy_ += multiplier*(exp(-10 * (d - 1)) - exp(-10 * (p_RadialBasis->min_val - 1)));
            const double fr = -10 * multiplier*(exp(-10 * (d - 1)) * id);
            gx[j] += fr * v0; gy[j] += fr * v1; gz[j] += fr * v2;
        }
    }

    // 1 / dist^k and the radial part per (mu, k), a column over the neighbors at a time, exactly as in
    // mtpr_flat_site: the moments below are bit-identical to those of the forward pass (and of the general loop)
    {
        const double* __restrict__ dist = nbh.dists.data();
        double* __restrict__ dk = tA;
        for (int j = 0; j < count; j++) dk[j] = 1.0;
        for (int k = 0; k < max_pow; k++) {
            double* __restrict__ ip = ipk + k*n;
            if (k > 0) for (int j = 0; j < count; j++) dk[j] *= dist[j];
            if (k > 0) for (int j = 0; j < count; j++) ip[j] = 1.0 / dk[j];
            else       for (int j = 0; j < count; j++) ip[j] = 1.0;
            for (int mu = 0; mu < K; mu++) {
                const double* __restrict__ f = rsum + (mu*2 + 0)*n;
                const double* __restrict__ g = rsum + (mu*2 + 1)*n;
                double* __restrict__ val = rad + ((mu*max_pow + k)*2 + 0)*n;
                double* __restrict__ dod = rad + ((mu*max_pow + k)*2 + 1)*n;
                for (int j = 0; j < count; j++) {
                    const double vl = f[j] * ip[j];
                    const double der = g[j] * ip[j] - k * vl / dist[j];
                    val[j] = vl;
                    dod[j] = der / dist[j];
                }
            }
        }
    }

    // ---- pass 1: basic moments (unless cached) and the weighted sums of their derivatives w.r.t. the positions ----
    double* const mvw = moment_vals.data();
    double* const sedw = site_energy_ders_wrt_moments_.data();
    const double* const mv = cached ? cached : mvw;             // moments
    const double* const sed = cached ? cached + amc : sedw;     // their site energy derivatives

    for (int i = 0; i < amc; i++) {
        dloss_dsenders[i] = 0.0;
        dloss_dmom[i] = 0.0;
    }
    if (!cached)
        for (int i = 0; i < amc; i++)
            mvw[i] = 0.0;
    for (int i = 0; i < alpha_index_basic_count; i++) {
        const int mu = alpha_index_basic[i][0];
        const int ax = alpha_index_basic[i][1];
        const int ay = alpha_index_basic[i][2];
        const int az = alpha_index_basic[i][3];
        const double* __restrict__ val = rad + ((mu*max_pow + ax + ay + az)*2)*n;
        const double* __restrict__ dod = val + n;
        const double* __restrict__ p0 = cpow + (0*max_pow + ax)*n;
        const double* __restrict__ p1 = cpow + (1*max_pow + ay)*n;
        const double* __restrict__ p2 = cpow + (2*max_pow + az)*n;

        if (!cached) {
            double* __restrict__ t = tP;
            for (int j = 0; j < count; j++) t[j] = val[j] * (p0[j] * p1[j] * p2[j]);
            double m = 0.0;
            for (int j = 0; j < count; j++) m += t[j];
            mvw[i] = m;
        }

        if (wts) {
            // the terms of four consecutive basic moments go to tA..tD and are summed together,
            // each in neighbor order, so that the four sequential sums overlap
            const int b = i % 4;
            const double* qx = (ax != 0) ? cpow + (0*max_pow + ax - 1)*n : p0;
            const double* qy = (ay != 0) ? cpow + (1*max_pow + ay - 1)*n : p0;
            const double* qz = (az != 0) ? cpow + (2*max_pow + az - 1)*n : p0;
            grad_pass1_loops[4*(ax != 0) + 2*(ay != 0) + (az != 0)](count, ax, ay, az, val, dod, p0, p1, p2,
                                                                   qx, qy, qz, wv, wx, wy, wz, tA + b*n);
            if (b == 3) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int j = 0; j < count; j++) {
                    s0 += tA[j]; s1 += tB[j]; s2 += tC[j]; s3 += tD[j];
                }
                dloss_dsenders[i - 3] = s0; dloss_dsenders[i - 2] = s1;
                dloss_dsenders[i - 1] = s2; dloss_dsenders[i] = s3;
            } else if (i == alpha_index_basic_count - 1)
                for (int c = 0; c <= b; c++) {
                    const double* __restrict__ t = tA + c*n;
                    double s = 0.0;
                    for (int j = 0; j < count; j++) s += t[j];
                    dloss_dsenders[i - b + c] = s;
                }
        }
    }

    // ---- the chain: moments, site energy, backpropagation (as in the general loop), unless cached ----
    if (!cached) {
        for (int i = 0; i < alpha_index_times_count; i++) {
            double val0 = mvw[alpha_index_times[i][0]];
            double val1 = mvw[alpha_index_times[i][1]];
            double val2 = alpha_index_times[i][2];
            mvw[alpha_index_times[i][3]] += val2 * val0 * val1;
        }

        if (!training) {
            buff_site_energy_ += linear_coeffs(type_central);
            for (int i = 0; i < alpha_scalar_moments; i++)
                buff_site_energy_ += linear_coeffs(species_count + i) * mvw[alpha_moment_mapping[i]];
        }

        memset(sedw, 0, amc * sizeof(double));
        for (int i = 0; i < alpha_scalar_moments; i++)
            sedw[alpha_moment_mapping[i]] = linear_coeffs(species_count + i);

        for (int i = alpha_index_times_count - 1; i >= 0; i--) {
            double val0 = mvw[alpha_index_times[i][0]];
            double val1 = mvw[alpha_index_times[i][1]];
            double val2 = alpha_index_times[i][2];

            sedw[alpha_index_times[i][1]] += sedw[alpha_index_times[i][3]] * val2 * val0;
            sedw[alpha_index_times[i][0]] += sedw[alpha_index_times[i][3]] * val2 * val1;
        }
    }

    for (int i = 0; i < alpha_index_basic_count; i++)
        dloss_dmom[i] = se_weight * sed[i];

    if (wts)
    {
        if (chain_ordered_)
            // the factors are final when used, so the mixed term is formed in the forward pass;
            // each array is accumulated in the same order as by the two passes below
            for (int i = 0; i < alpha_index_times_count; i++) {
                const int i0 = alpha_index_times[i][0];
                const int i1 = alpha_index_times[i][1];
                const int i3 = alpha_index_times[i][3];
                double val0 = mv[i0];
                double val1 = mv[i1];
                double val2 = alpha_index_times[i][2];

                dloss_dsenders[i3] += dloss_dsenders[i1] * val2*val0;
                dloss_dsenders[i3] += dloss_dsenders[i0] * val2*val1;

                dloss_dmom[i1] += dloss_dsenders[i0] * sed[i3] * val2;
                dloss_dmom[i0] += dloss_dsenders[i1] * sed[i3] * val2;
            }
        else {
            for (int i = 0; i < alpha_index_times_count; i++) {
                double val0 = mv[alpha_index_times[i][0]];
                double val1 = mv[alpha_index_times[i][1]];
                double val2 = alpha_index_times[i][2];

                dloss_dsenders[alpha_index_times[i][3]] += dloss_dsenders[alpha_index_times[i][1]] * val2*val0;
                dloss_dsenders[alpha_index_times[i][3]] += dloss_dsenders[alpha_index_times[i][0]] * val2*val1;
            }

            for (int i = 0; i < alpha_index_times_count; i++) {
                double val2 = alpha_index_times[i][2];

                dloss_dmom[alpha_index_times[i][1]] += dloss_dsenders[alpha_index_times[i][0]] *
                    sed[alpha_index_times[i][3]] * val2;

                dloss_dmom[alpha_index_times[i][0]] += dloss_dsenders[alpha_index_times[i][1]] *
                    sed[alpha_index_times[i][3]] * val2;
            }
        }

        for (int i = alpha_index_times_count - 1; i >= 0; i--) {
            double val0 = mv[alpha_index_times[i][0]];
            double val1 = mv[alpha_index_times[i][1]];
            double val2 = alpha_index_times[i][2];

            dloss_dmom[alpha_index_times[i][0]] += dloss_dmom[alpha_index_times[i][3]] * val2*val1;
            dloss_dmom[alpha_index_times[i][1]] += dloss_dmom[alpha_index_times[i][3]] * val2*val0;
        }
    }

    // ---- pass 2: site energy derivatives (not needed in training), and the basic moments contracted per neighbor and mu ----
    // With e = P / dist^k (P = product of the coordinate powers) of a basic moment and a neighbor:
    //   acc0 = sum_i dloss_dmom_i * e,   acc1 = sum_i sed_i * e,   acc2 = sum_i sed_i * k_i * e,
    //   acc3 = sum_i sed_i * (weight, grad P) / dist^k           (sed = site_energy_ders_wrt_moments_)
    for (int i = 0; i < alpha_index_basic_count; i++) {
        const int mu = alpha_index_basic[i][0];
        const int ax = alpha_index_basic[i][1];
        const int ay = alpha_index_basic[i][2];
        const int az = alpha_index_basic[i][3];
        const int k = ax + ay + az;
        const double sd = sed[i];
        const double dm = dloss_dmom[i];
        const double sdk = sd * k;
        const double* __restrict__ val = rad + ((mu*max_pow + k)*2)*n;
        const double* __restrict__ dod = val + n;
        const double* __restrict__ ip = ipk + k*n;
        const double* __restrict__ p0 = cpow + (0*max_pow + ax)*n;
        const double* __restrict__ p1 = cpow + (1*max_pow + ay)*n;
        const double* __restrict__ p2 = cpow + (2*max_pow + az)*n;
        double* __restrict__ P = tP;
        double* __restrict__ dPx = tB;      // derivatives of P w.r.t. the coordinates
        double* __restrict__ dPy = tC;
        double* __restrict__ dPz = tD;
        double* __restrict__ a0 = acc + (mu*4 + 0)*n;
        double* __restrict__ a1 = acc + (mu*4 + 1)*n;
        double* __restrict__ a2 = acc + (mu*4 + 2)*n;
        double* __restrict__ a3 = acc + (mu*4 + 3)*n;

        if (training && !wts) {
            // Only the energy gradient is requested. Preserve the order
            // of multiplications in the general accumulator below.
            for (int j = 0; j < count; ++j)
                a0[j] += dm * (ip[j] * (p0[j] * p1[j] * p2[j]));
            continue;
        }
        if (training && wts) {
            const double* qx = (ax != 0) ? cpow + (0*max_pow + ax - 1)*n : p0;
            const double* qy = (ay != 0) ? cpow + (1*max_pow + ay - 1)*n : p0;
            const double* qz = (az != 0) ? cpow + (2*max_pow + az - 1)*n : p0;
            grad_pass2_loops[4*(ax != 0) + 2*(ay != 0) + (az != 0)](count, ax, ay, az, dm, sd, sdk, ip,
                                                                   p0, p1, p2, qx, qy, qz, wx, wy, wz, a0, a1, a2, a3);
            continue;
        }

        for (int j = 0; j < count; j++) P[j] = p0[j] * p1[j] * p2[j];
        if (ax != 0) {
            const double* __restrict__ q = cpow + (0*max_pow + ax - 1)*n;
            for (int j = 0; j < count; j++) dPx[j] = ax * q[j] * p1[j] * p2[j];
        } else
            for (int j = 0; j < count; j++) dPx[j] = 0.0;
        if (ay != 0) {
            const double* __restrict__ q = cpow + (1*max_pow + ay - 1)*n;
            for (int j = 0; j < count; j++) dPy[j] = ay * p0[j] * q[j] * p2[j];
        } else
            for (int j = 0; j < count; j++) dPy[j] = 0.0;
        if (az != 0) {
            const double* __restrict__ q = cpow + (2*max_pow + az - 1)*n;
            for (int j = 0; j < count; j++) dPz[j] = az * p0[j] * p1[j] * q[j];
        } else
            for (int j = 0; j < count; j++) dPz[j] = 0.0;

        if (!training)
            for (int j = 0; j < count; j++) {
                const double m0 = P[j] * dod[j];
                gx[j] += sd * (m0 * vx[j] + val[j] * dPx[j]);
                gy[j] += sd * (m0 * vy[j] + val[j] * dPy[j]);
                gz[j] += sd * (m0 * vz[j] + val[j] * dPz[j]);
            }

        for (int j = 0; j < count; j++) a0[j] += dm * (ip[j] * P[j]);
        if (wts)
            for (int j = 0; j < count; j++) {
                const double e = ip[j] * P[j];
                a1[j] += sd * e;
                a2[j] += sdk * e;
                a3[j] += sd * ip[j] * (wx[j] * dPx[j] + wy[j] * dPy[j] + wz[j] * dPz[j]);
            }
    }

    if (!training)
        for (int j = 0; j < count; j++)
            buff_site_energy_ders_[j] = Vector3(gx[j], gy[j], gz[j]);

    // ---- pass 3: gradient w.r.t. the radial coefficients ----
    for (int j = 0; j < count; j++) {
        double* grad = &out_grad_accumulator[(C*type_central + flat_work_.types[j])*R*K];
        const double* rvj = rv + (size_t)j*R;
        const double* rdj = rd + (size_t)j*R;
        const double wvd = wts ? wv[j] * invd[j] : 0.0;
        for (int mu = 0; mu < K; mu++) {
            double a = acc[(mu*4 + 0)*n + j];                       //from basic moments
            double b = 0.0;
            if (wts) {                                              //from basic moment ders
                a += acc[(mu*4 + 3)*n + j] - wvd * invd[j] * acc[(mu*4 + 2)*n + j];
                b = wvd * acc[(mu*4 + 1)*n + j];
            }
            for (int xi = 0; xi < R; xi++)
                grad[mu*R + xi] += rvj[xi] * a + rdj[xi] * b;
        }
    }

    // ---- gradient w.r.t. the linear coefficients ----
    out_grad_accumulator[coeff_count + type_central] += se_weight;
    for (int i = 0; i < alpha_scalar_moments; i++)
    {
        out_grad_accumulator[i + coeff_count + species_count] += se_weight * mv[alpha_moment_mapping[i]];      //from site energy

        if (wts)
            out_grad_accumulator[i + coeff_count + species_count] += dloss_dsenders[alpha_moment_mapping[i]];           //from site forces
    }

    return true;
}

void MLMTPR::AccumulateCombinationGrad( const Neighborhood& nbh,
                                        std::vector<double>& out_grad_accumulator,
                                        const double se_weight,
                                        const Vector3* se_ders_weights) 
{
    if (fast_site_energy && AccumulateCombinationGradFlat(nbh, out_grad_accumulator, se_weight, se_ders_weights))
        return;

    int C = species_count;                      //number of different species in current potential
    int K = radial_func_count;                      //number of radial functions in current potential
    int R = p_RadialBasis->size;  //number of Chebyshev polynomials constituting one radial function
    int M = mbasis_size;                     //size of magnetic basis size

    int coeff_count = C*C*R*K*M*M;

    buff_site_energy_ders_.resize(nbh.count);
    out_grad_accumulator.resize(CoeffCount());

    buff_site_energy_ = 0.0;
    FillWithZero(buff_site_energy_ders_);

    bool magmom_treating = (cfg_magnetic_basis_val.size2 > 1); // switches off magnetic staff if false

    {
        site_energy_ders_wrt_moments_.resize(alpha_moments_count);
        std::vector<double> mom_val(alpha_moments_count);

        for (int i = 0; i < alpha_moments_count; i++)
        {
            mom_val[i] = 0;
            site_energy_ders_wrt_moments_[i] = 0;
        }

        moment_ders.set(0);

        //derivatives of the basic moments (mom_val) wrt interatomic distances (NeighbVect_j[a])
        Array3D mom_jacobian_(alpha_index_basic_count, nbh.count, 3);
        mom_jacobian_.set(0);

        //derivatives of the basic moments (mom_val) wrt radial coefficients (regression_coeffs[....])
        Array3D mom_rad_jacobian_(alpha_index_basic_count, C, R*K*M*M);
        mom_rad_jacobian_.set(0);

        //derivatives of the loss function wrt (mixed derivatives of basic moments wrt radial coefficients wrt coordinates)
        Array3D dloss_dmom_rad_coord_jacobian_(alpha_index_basic_count, C, R*K*M*M);
        dloss_dmom_rad_coord_jacobian_.set(0);

        //derivatives of the loss functions wrt site energies
        vector<double> dloss_dsenders(alpha_moments_count);
        memset(&dloss_dsenders[0], 0, alpha_moments_count*sizeof(double));

        //derivatives of the loss functions wrt the basic moments (mom_val)
        vector<double>dloss_dmom(alpha_moments_count);
        memset(&dloss_dmom[0], 0, alpha_moments_count*sizeof(double));

        // max_alpha_index_basic calculation
        int max_alpha_index_basic = 0;
        for (int i = 0; i < alpha_index_basic_count; i++)
            max_alpha_index_basic = max(max_alpha_index_basic,
                alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3]);

        max_alpha_index_basic++;
        std::vector<double> auto_dist_powers_(max_alpha_index_basic);
        std::vector<Vector3> auto_coords_powers_(max_alpha_index_basic);

        int type_central = type_from_atomic_number(nbh.my_type);

        if (type_central>=species_count)
            throw MlipException("Too few species count in the MTP potential!");

        for (int j = 0; j < nbh.count; j++) {
            const Vector3& NeighbVect_j = nbh.vecs[j];

            // calculates vals and ders for j-th atom in the neighborhood
            p_RadialBasis->CalcDers(nbh.dists[j]);
            for (int xi = 0; xi < p_RadialBasis->size; xi++)
                p_RadialBasis->vals[xi] *= scaling;
            for (int xi = 0; xi < p_RadialBasis->size; xi++)
                p_RadialBasis->ders[xi] *= scaling;

            auto_dist_powers_[0] = 1;
            auto_coords_powers_[0] = Vector3(1, 1, 1);
            for (int k = 1; k < max_alpha_index_basic; k++) {
                auto_dist_powers_[k] = auto_dist_powers_[k - 1] * nbh.dists[j];
                for (int a = 0; a < 3; a++)
                    auto_coords_powers_[k][a] = auto_coords_powers_[k - 1][a] * NeighbVect_j[a];
            }

            int type_outer = type_from_atomic_number(nbh.types[j]); 

            for (int i = 0; i < alpha_index_basic_count; i++) {

                double val = 0;
                double der = 0;

                int mu = alpha_index_basic[i][0];
                int k = alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3];

                double powk = 1.0 / auto_dist_powers_[k];

                double pow0 = auto_coords_powers_[alpha_index_basic[i][1]][0];
                double pow1 = auto_coords_powers_[alpha_index_basic[i][2]][1];
                double pow2 = auto_coords_powers_[alpha_index_basic[i][3]][2];

                double mult0 = pow0*pow1*pow2;

                for (int beta = 0; beta < M; beta++) { 
                    for (int gamma = 0; gamma < M; gamma++) 
                    {
                        double mag_val_mag_val;
                        if (magmom_treating)
                            mag_val_mag_val = cfg_magnetic_basis_val(nbh.my_ind, beta) *
                                              cfg_magnetic_basis_val(nbh.inds[j], gamma);
                        else 
                            mag_val_mag_val = 1.0;

                        for (int xi = 0; xi < R; xi++) {
                            int idx = (type_central*C + type_outer)*K*R*M*M + M*M*(mu * R + xi) + beta*M + gamma;
                            double rad_val_mag_val_mag_val = p_RadialBasis->vals[xi] * mag_val_mag_val;
                            double rad_der_mag_val_mag_val = p_RadialBasis->ders[xi] * mag_val_mag_val;
                            val += regression_coeffs[idx] * rad_val_mag_val_mag_val * powk;
                            der += regression_coeffs[idx] * rad_der_mag_val_mag_val;

                            mom_val[i] += regression_coeffs[idx] * rad_val_mag_val_mag_val * powk*mult0;

                            mom_rad_jacobian_(i, type_outer, M*M*(mu * R + xi) + beta*M + gamma) += rad_val_mag_val_mag_val * 
                                                                                            powk * mult0;

                            if (se_ders_weights != nullptr)
                            {
                                double derx = (NeighbVect_j[0] / nbh.dists[j])*(rad_der_mag_val_mag_val * powk*mult0 - rad_val_mag_val_mag_val * k*powk*mult0 / nbh.dists[j]);
                                double dery = (NeighbVect_j[1] / nbh.dists[j])*(rad_der_mag_val_mag_val * powk*mult0 - rad_val_mag_val_mag_val * k*powk*mult0 / nbh.dists[j]);
                                double derz = (NeighbVect_j[2] / nbh.dists[j])*(rad_der_mag_val_mag_val * powk*mult0 - rad_val_mag_val_mag_val * k*powk*mult0 / nbh.dists[j]);

                                if (alpha_index_basic[i][1] != 0) {
                                    derx += rad_val_mag_val_mag_val * powk * alpha_index_basic[i][1]
                                        * auto_coords_powers_[alpha_index_basic[i][1] - 1][0]
                                        * pow1
                                        * pow2;
                                }

                                if (alpha_index_basic[i][2] != 0) {
                                    dery += rad_val_mag_val_mag_val * powk* alpha_index_basic[i][2]
                                        * pow0
                                        * auto_coords_powers_[alpha_index_basic[i][2] - 1][1]
                                        * pow2;
                                }

                                if (alpha_index_basic[i][3] != 0) {
                                    derz += rad_val_mag_val_mag_val * powk* alpha_index_basic[i][3]
                                        * pow0
                                        * pow1
                                        * auto_coords_powers_[alpha_index_basic[i][3] - 1][2];
                                }

                                dloss_dmom_rad_coord_jacobian_(i, type_outer, M*M*(mu * R + xi) + beta*M + gamma) += se_ders_weights[j][0] * derx;
                                dloss_dmom_rad_coord_jacobian_(i, type_outer, M*M*(mu * R + xi) + beta*M + gamma) += se_ders_weights[j][1] * dery;
                                dloss_dmom_rad_coord_jacobian_(i, type_outer, M*M*(mu * R + xi) + beta*M + gamma) += se_ders_weights[j][2] * derz;
                            }
                        }
                    }
                }

                der = der * powk - k * val / nbh.dists[j];
                mult0 *= der / nbh.dists[j];

                mom_jacobian_(i, j, 0) += mult0 * NeighbVect_j[0];
                mom_jacobian_(i, j, 1) += mult0 * NeighbVect_j[1];
                mom_jacobian_(i, j, 2) += mult0 * NeighbVect_j[2];
                
                if (alpha_index_basic[i][1] != 0) {
                    mom_jacobian_(i, j, 0) += val * alpha_index_basic[i][1]
                        * auto_coords_powers_[alpha_index_basic[i][1] - 1][0]
                        * pow1
                        * pow2;
                }
                if (alpha_index_basic[i][2] != 0) {
                    mom_jacobian_(i, j, 1) += val * alpha_index_basic[i][2]
                        * pow0
                        * auto_coords_powers_[alpha_index_basic[i][2] - 1][1]
                        * pow2;
                }
                if (alpha_index_basic[i][3] != 0) {
                    mom_jacobian_(i, j, 2) += val * alpha_index_basic[i][3]
                        * pow0
                        * pow1
                        * auto_coords_powers_[alpha_index_basic[i][3] - 1][2];
                }
            }
            //Repulsive term 
            if (p_RadialBasis->GetRBTypeString()=="RBChebyshev_repuls")
            if (nbh.dists[j] < p_RadialBasis->min_val)
            {
                double multiplier = 10000;
                buff_site_energy_ += multiplier*(exp(-10 * (nbh.dists[j] - 1)) - exp(-10 * (p_RadialBasis->min_val - 1)));
                for (int a = 0; a < 3; a++)
                    buff_site_energy_ders_[j][a] += -10 * multiplier*(exp(-10 * (nbh.dists[j] - 1)) / nbh.dists[j])*nbh.vecs[j][a];
            }
        }
        // Next: calculating non-elementary b_i
        for (int i = 0; i < alpha_index_times_count; i++) {
            double val0 = mom_val[alpha_index_times[i][0]];
            double val1 = mom_val[alpha_index_times[i][1]];
            double val2 = alpha_index_times[i][2];
            mom_val[alpha_index_times[i][3]] += val2 * val0 * val1;
        }
        // convolving with coefficients
        buff_site_energy_ += linear_coeffs(type_central);
        for (int i = 0; i < alpha_scalar_moments; i++)
            buff_site_energy_ += linear_coeffs(species_count + i) * mom_val[alpha_moment_mapping[i]];

        // Backpropagation starts

        // Backpropagation step 1: site energy derivative is the corresponding linear combination
        for (int i = 0; i < alpha_scalar_moments; i++)
            site_energy_ders_wrt_moments_[alpha_moment_mapping[i]] = linear_coeffs(species_count + i);

        // Backpropagation step 2: expressing through basic moments:
        for (int i = alpha_index_times_count - 1; i >= 0; i--) {
            double val0 = mom_val[alpha_index_times[i][0]];
            double val1 = mom_val[alpha_index_times[i][1]];
            double val2 = alpha_index_times[i][2];

            site_energy_ders_wrt_moments_[alpha_index_times[i][1]] +=
                site_energy_ders_wrt_moments_[alpha_index_times[i][3]]
                * val2 * val0;
            site_energy_ders_wrt_moments_[alpha_index_times[i][0]] +=
                site_energy_ders_wrt_moments_[alpha_index_times[i][3]]
                * val2 * val1;
        }
        // Backpropagation step 3: multiply by the Jacobian:
        //if (se_ders_weights != nullptr)
            for (int i = 0; i < alpha_index_basic_count; i++)
                for (int j = 0; j < nbh.count; j++)
                    for (int a = 0; a < 3; a++) {
                        buff_site_energy_ders_[j][a] += site_energy_ders_wrt_moments_[i] * mom_jacobian_(i, j, a);

                        if (se_ders_weights != nullptr)
                        dloss_dsenders[i] += se_ders_weights[j][a] * mom_jacobian_(i, j, a);
                    }

        for (int i = 0; i < alpha_index_basic_count; i++)
            dloss_dmom[i] = se_weight * site_energy_ders_wrt_moments_[i];

        if (se_ders_weights)
        {
            for (int i = 0; i < alpha_index_times_count; i++) {
                double val0 = mom_val[alpha_index_times[i][0]];
                double val1 = mom_val[alpha_index_times[i][1]];
                double val2 = alpha_index_times[i][2];

                dloss_dsenders[alpha_index_times[i][3]] += dloss_dsenders[alpha_index_times[i][1]] * val2*val0;
                dloss_dsenders[alpha_index_times[i][3]] += dloss_dsenders[alpha_index_times[i][0]] * val2*val1;
            }

            for (int i = 0; i < alpha_index_times_count; i++) {
                //              double val0 = mom_val[alpha_index_times[i][0]];
                //              double val1 = mom_val[alpha_index_times[i][1]];
                double val2 = alpha_index_times[i][2];

                dloss_dmom[alpha_index_times[i][1]] += dloss_dsenders[alpha_index_times[i][0]] *
                    site_energy_ders_wrt_moments_[alpha_index_times[i][3]] * val2;

                dloss_dmom[alpha_index_times[i][0]] += dloss_dsenders[alpha_index_times[i][1]] *
                    site_energy_ders_wrt_moments_[alpha_index_times[i][3]] * val2;
            }

            for (int i = alpha_index_times_count - 1; i >= 0; i--) {
                double val0 = mom_val[alpha_index_times[i][0]];
                double val1 = mom_val[alpha_index_times[i][1]];
                double val2 = alpha_index_times[i][2];

                dloss_dmom[alpha_index_times[i][0]] += dloss_dmom[alpha_index_times[i][3]] * val2*val1;
                dloss_dmom[alpha_index_times[i][1]] += dloss_dmom[alpha_index_times[i][3]] * val2*val0;
            }
        }
        for (int i = 0; i < alpha_index_basic_count; i++)
            for (int j = 0; j < C; j++)
                for (int k = 0; k < R*K*M*M; k++)
                {
                    out_grad_accumulator[(C*type_central + j)*R*K*M*M + k] += dloss_dmom[i] * mom_rad_jacobian_(i, j, k); //from basic moments

                    if (se_ders_weights != nullptr)  //if (wgt_eqtn_forces != 0)       /// CHECK IT CAREFULLY!!!!
                    out_grad_accumulator[(C*type_central + j)*R*K*M*M + k] += site_energy_ders_wrt_moments_[i] * dloss_dmom_rad_coord_jacobian_(i, j, k); //from basic moment ders 
                }

        out_grad_accumulator[coeff_count + type_central] += se_weight;
        for (int i = 0; i < alpha_scalar_moments; i++)
        {
            out_grad_accumulator[i + coeff_count + species_count] += se_weight * mom_val[alpha_moment_mapping[i]];      //from site energy

            if (se_ders_weights != nullptr)
                out_grad_accumulator[i + coeff_count + species_count] += dloss_dsenders[alpha_moment_mapping[i]];           //from site forces
        }
    }
}

void MLMTPR::AddPenaltyGrad(const double coeff,                             // Must calculate add penalty and optionally (if out_penalty_grad_accumulator != nullptr) its gradient w.r.t. coefficients multiplied by coeff to out_penalty
                            double& out_penalty_accumulator,
                            Array1D* out_penalty_grad_accumulator)
{
    const int C = species_count;
    const int K = radial_func_count;
    const int R = p_RadialBasis->size;
    const int M = mbasis_size;

    // A loss-only call passes no vector. Resolve its storage once inside
    // the guard. ICC 19 can hoist the vector's data load out of the
    // guarded inner loops and dereference a null vector at -O3.
    double* gradient = nullptr;
    if (out_penalty_grad_accumulator != nullptr) {
        out_penalty_grad_accumulator->resize(CoeffCount());
        gradient = out_penalty_grad_accumulator->data();
    }

	//this normalizes the sum of squares of coefficients in C*C*R dimensions to 1 for each K
    for (int k = 0; k < K; k++)
    {
        double norm = 0;

        for (int i = 0; i < C; i++)
            for (int j = 0; j < C; j++)
                for (int l = 0; l < R; l++)
                    for (int beta = 0; beta < M; beta++)
                        for (int gamma = 0; gamma < M; gamma++) {
                            int idx = (i*C + j)*K*R*M*M + M*M*(k*R + l) + beta*M + gamma;
                            norm += regression_coeffs[idx] * regression_coeffs[idx];
                        }

        out_penalty_accumulator += coeff * (norm - 1) * (norm - 1);

        if (gradient)
            for (int i = 0; i < C; i++)
                for (int j = 0; j < C; j++)
                    for (int l = 0; l < R; l++)
                        for (int beta = 0; beta < M; beta++)
                            for (int gamma = 0; gamma < M; gamma++) {
                                int idx = (i*C + j)*K*R*M*M + M*M*(k*R + l) + beta*M + gamma;
                                gradient[idx] += coeff * 4 * (norm - 1) * regression_coeffs[idx];
                            }
    }

	//this is targeted on making the radial functions for different K orthogonal
    for (int k1 = 0; k1 < K; k1++)
        for (int k2 = k1 + 1; k2 < K; k2++)
        {
            double scal = 0;

            for (int i = 0; i < C; i++)
                for (int j = 0; j < C; j++)
                    for (int l = 0; l < R; l++)
                        for (int beta = 0; beta < M; beta++)
                            for (int gamma = 0; gamma < M; gamma++) {
                                int idx1 = (i*C + j)*K*R*M*M + M*M*(k1*R + l) + beta*M + gamma;
                                int idx2 = (i*C + j)*K*R*M*M + M*M*(k2*R + l) + beta*M + gamma;
                                scal += regression_coeffs[idx1] * regression_coeffs[idx2];
                            }

            out_penalty_accumulator += coeff * scal*scal;

            if (gradient)
                for (int i = 0; i < C; i++)
                    for (int j = 0; j < C; j++)
                        for (int l = 0; l < R; l++)
                            for (int beta = 0; beta < M; beta++)
                                for (int gamma = 0; gamma < M; gamma++) { 
                                    int idx1 = (i*C + j)*K*R*M*M + M*M*(k1*R + l) + beta*M + gamma;
                                    int idx2 = (i*C + j)*K*R*M*M + M*M*(k2*R + l) + beta*M + gamma;
                                    gradient[idx1] += coeff * 2 * scal*regression_coeffs[idx2];
                                    gradient[idx2] += coeff * 2 * scal*regression_coeffs[idx1];
                                }
        }

	//contribution from regularization of SLAE matrix
	for (int i=0; i<LinSize();i++)
		out_penalty_accumulator+=linear_coeffs(i)*linear_coeffs(i)*reg_vector[i];

	//contribution from regularization of SLAE matrix
    if (gradient)
        for (int i = 0; i < LinSize(); ++i)
            gradient[Rsize()+i] += 2*linear_coeffs(i)*reg_vector[i];
		
}

std::vector<int> MLMTPR::LinBasisDegrees() const
{
    std::vector<int> deg(alpha_moments_count, 0);
    for (int i = 0; i < alpha_index_basic_count; i++)
        deg[i] = 1;
    for (int i = 0; i < alpha_index_times_count; i++) {
        const int* t = alpha_index_times[i];
        if (deg[t[0]] == 0 || deg[t[1]] == 0)
            return std::vector<int>();
        const int d = deg[t[0]] + deg[t[1]];
        if (t[3] < alpha_index_basic_count || (deg[t[3]] != 0 && deg[t[3]] != d))
            return std::vector<int>();
        deg[t[3]] = d;
    }
    std::vector<int> res(species_count + alpha_scalar_moments, 0);
    for (int i = 0; i < alpha_scalar_moments; i++) {
        res[species_count + i] = deg[alpha_moment_mapping[i]];
        if (res[species_count + i] == 0)
            return std::vector<int>();
    }
    return res;
}

void MLMTPR::Orthogonalize()
{
    const int C = species_count;
    const int K = radial_func_count;
    const int R = p_RadialBasis->size;
    const int M = mbasis_size;

	//making the radial functions for different K orthogonal
    for (int k = 0; k < K; k++)
    {
        for (int k2 = 0; k2 < k; k2++) {
            double norm = 0;

            for (int i = 0; i < C; i++)
                for (int j = 0; j < C; j++)
                    for (int l = 0; l < R; l++)
                        for (int beta = 0; beta < M; beta++)
                            for (int gamma = 0; gamma < M; gamma++) {
                                int idx = (i*C + j)*K*R*M*M + M*M*(k*R + l) + beta*M + gamma;
                                norm += regression_coeffs[idx] * regression_coeffs[idx];
                            }

            double scal = 0;
            for (int i = 0; i < C; i++)
                for (int j = 0; j < C; j++)
                    for (int l = 0; l < R; l++)
                        for (int beta = 0; beta < M; beta++)
                            for (int gamma = 0; gamma < M; gamma++) {
                                int idx = (i*C + j)*K*R*M*M + M*M*(k*R + l) + beta*M + gamma;
                                int idx2 = (i*C + j)*K*R*M*M + M*M*(k2*R + l) + beta*M + gamma;
                                scal += regression_coeffs[idx] * regression_coeffs[idx2];
                            }

            for (int i = 0; i < C; i++)
                for (int j = 0; j < C; j++)
                    for (int l = 0; l < R; l++)
                        for (int beta = 0; beta < M; beta++)
                            for (int gamma = 0; gamma < M; gamma++) {
                                int idx = (i*C + j)*K*R*M*M + M*M*(k*R + l) + beta*M + gamma;
                                int idx2 = (i*C + j)*K*R*M*M + M*M*(k2*R + l) + beta*M + gamma;
                                regression_coeffs[idx] -= regression_coeffs[idx2] * scal / norm;
                            }
        }

        {
            double norm = 0;

			//this normalizes the sum of squares of coefficients in C*C*R dimensions to 1 for each K
            for (int i = 0; i < C; i++)
                for (int j = 0; j < C; j++)
                    for (int l = 0; l < R; l++)
                        for (int beta = 0; beta < M; beta++)
                            for (int gamma = 0; gamma < M; gamma++) {
                                int idx = (i*C + j)*K*R*M*M + M*M*(k*R + l) + beta*M + gamma;
                                norm += regression_coeffs[idx] * regression_coeffs[idx]+1e-10;
                            }

            norm = sqrt(norm);
            for (int i = 0; i < C; i++)
                for (int j = 0; j < C; j++)
                    for (int l = 0; l < R; l++)
                        for (int beta = 0; beta < M; beta++)
                            for (int gamma = 0; gamma < M; gamma++) {
                                int idx = (i*C + j)*K*R*M*M + M*M*(k*R + l) + beta*M + gamma;
                                regression_coeffs[idx] /= norm;
                            }
        }
    }
}

void MLMTPR::AddSpecies(std::set<int> species, bool init_random)
{
    MPI_Barrier(mpi.comm);

    //This means no coefficients were present in MTPR potential, and the atomic_numbers should be cleared
    if (!inited)
    {
        species_count=0;
        atomic_numbers.clear();
        regression_coeffs.resize(alpha_count - 1);
    }

    //species detected in the training set
    vector<int> db_species(atomic_numbers);

    for (int sp : species)
    {
        if (std::find(db_species.begin(), db_species.end(), sp) == db_species.end())
            db_species.push_back(sp);
    }

    MPI_Barrier(mpi.comm);
    int maxlen = 0;
    int this_size = (int)db_species.size();
    MPI_Allreduce(&this_size, &maxlen, 1, MPI_INT, MPI_MAX, mpi.comm);                     //finding maximum lengths of db_species among the processes

    vector<int> sendbuf(maxlen);		//constructing a sending buffers of equal sizes for all processes
    std::fill(sendbuf.begin(), sendbuf.end(), -1);   //fill sendbuf with -1
    memcpy(&sendbuf[0], &db_species[0], db_species.size() * sizeof(int));  //fill some parts of the sendbuf with actual species detected for each process (for a part of the training set)  

    vector<int> total_species(mpi.size*maxlen);   //constructing the receiving buffer
    std::fill(total_species.begin(), total_species.end(), -1);
    MPI_Barrier(mpi.comm);

    MPI_Allgather(&sendbuf[0], maxlen, MPI_INT, &total_species[0], maxlen, MPI_INT, mpi.comm);    //fill the array with species from all processes

    sort(total_species.begin(), total_species.end());

    for (int i = 0; i < mpi.size*maxlen; i++)                                        //adding new species to the MTPR potential
        if (total_species[i] >= 0)
            if (std::find(atomic_numbers.begin(), atomic_numbers.end(), total_species[i]) == atomic_numbers.end())
                atomic_numbers.push_back(total_species[i]);

    int new_spec = (int)atomic_numbers.size();  //new number of species (after adding new atomic types)
    int old_spec = species_count;               //old number of species

    for (int i=0; i< new_spec; i++)
        if (std::find(total_species.begin(), total_species.end(), atomic_numbers[i]) == total_species.end())
        {
            string errmsg = "Atomic number " + std::to_string(atomic_numbers[i]) + " from the MTP is not present in the training set. You are doing something wrong!";
            ERROR(errmsg);
        }

    if (old_spec < new_spec) {
        int K = radial_func_count;                        //number of radial functions in current potential
        int R = p_RadialBasis->size;               //number of Chebyshev polynomials constituting one radial function  
        int M = mbasis_size;

        //the code below does the rearrangement of the present coefficients in the memory and adding of the new ones
        vector<double> old_radial(old_spec*old_spec*K*R);
        if (old_radial.size() > 0)
            memcpy(&old_radial[0], &regression_coeffs[0], old_spec*old_spec*K*R * sizeof(double));

        // rearrange and extend the linear coefficients
        int nlin_old = LinSize();
        regression_coeffs.resize(Rsize() + nlin_old + new_spec - old_spec);

        for (int i = nlin_old + new_spec - old_spec - 1; i >= new_spec; i--)
            linear_coeffs(i) = linear_coeffs(i - new_spec + old_spec);

        for (int i = old_spec - 1; i >= 0; i--)
            linear_coeffs(i) = linear_coeffs(i);

        for (int i = 0; i < new_spec - old_spec; i++)
            linear_coeffs(i + old_spec) = 0;

        // rearrange and extend the radial coefficients
        species_count = new_spec;
        regression_coeffs.resize(new_spec*new_spec*K*R*M*M + nlin_old + new_spec - old_spec);

        std::random_device rand_device;
        std::default_random_engine generator(rand_device());
        std::uniform_real_distribution<> uniform(-1.0, 1.0);

        int pair = 0;
        int old_pair = 0;
        for (int p1 = 0; p1 < new_spec; p1++) {
            for (int p2 = 0; p2 < new_spec; p2++) {
                if ((p1 < old_spec) && (p2 < old_spec)) {
                    for (int i = 0; i < K*R*M*M; i++)
                        regression_coeffs[pair*K*R*M*M + i] = old_radial[old_pair*K*R*M*M + i];
                    old_pair++;
                }
                else 
                {
                    if (init_random)
                        for (int i = 0; i < K; i++)
                        {
                            for (int j = 0; j < R; j++)
                                for (int alpha = 0; alpha < M; alpha++)
                                    for (int beta = 0; beta < M; beta++)
                                        regression_coeffs[pair*K*R*M*M + (i * R + j)*M*M + alpha * M + beta] = 5e-7*uniform(generator);

                            for (int alpha = 0; alpha < M; alpha++)
                                for (int beta = 0; beta < M; beta++)
                                    regression_coeffs[pair*K*R*M*M + (i * R + min(i, R))*M*M + alpha * M + beta] = 1e-7*(1 + uniform(generator));
                        }
                    else
                    //setting the new coefficients to default values (in case of random initial guess they will be overwritten)
                        for (int i = 0; i < K; i++) 
                        {
                            for (int j = 0; j < R; j++)
                                for (int alpha = 0; alpha < M; alpha++)
                                    for (int beta = 0; beta < M; beta++)
                                        regression_coeffs[pair*K*R*M*M + (i * R + j)*M*M + alpha * M + beta] = 1e-6;

                            for (int alpha = 0; alpha < M; alpha++)
                                for (int beta = 0; beta < M; beta++)
                                    regression_coeffs[pair*K*R*M*M + (i * R + min(i, R))*M*M + alpha * M + beta] = 1e-3*(pair + 1);
                        }
                }
                pair++;
            }
        }
        MemAlloc();     //resize EFS components and basis functions
    }

    reg_vector.resize(alpha_scalar_moments + species_count); //resize the regularization vector

    MPI_Bcast(&Coeff()[0], CoeffCount(), MPI_DOUBLE, 0, mpi.comm);

    inited = true;
}
