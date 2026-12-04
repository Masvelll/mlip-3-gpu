/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Contributors: Evgeny Podryabinkin
 */

#ifndef MLIP_LAMMPS_INTERFACE_H
#define MLIP_LAMMPS_INTERFACE_H


#include "basic_potentials.h"


 // class allows one to use potentials embedded in LAMMPS. It is implemented via files exchange with LAMMPS that should be launched by MLIP for EFS calculation
class LAMMPS_potential : public AnyPotential, protected InitBySettings
{
private:
    const int io_max_attemps = 5; // number of attempts to read/write files 

    std::string input_filename;   // input filename for LAMMPS with configuration (dump)
    std::string output_filename;  // input filename for LAMMPS with configuration (dump)
    std::string start_command;    // command to OS environment launching LAMMPS

    void InitSettings()           // Sets correspondence between variables and setting names in settings file
    {
        MakeSetting(input_filename, "input_file");
        MakeSetting(output_filename, "output_file");
        MakeSetting(start_command, "start_command");
    }

public:
    LAMMPS_potential(const Settings& settings)
    {
        InitSettings();
        ApplySettings(settings);
    }
    LAMMPS_potential(   const std::string& _input_filename,
                        const std::string& _output_filename,
                        const std::string& _start_command) :
                        input_filename(_input_filename),
                        output_filename(_output_filename),
                        start_command(_start_command) {}

    void CalcEFS(Configuration& conf);
};

#endif //#ifndef MLIP_LAMMPS_INTERFACE_H

