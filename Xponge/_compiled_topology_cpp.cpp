#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

py::array_t<std::int32_t> vector_to_array(const std::vector<std::int32_t>& values) {
    py::array_t<std::int32_t> array(values.size());
    auto* data = static_cast<std::int32_t*>(array.request().ptr);
    std::copy(values.begin(), values.end(), data);
    return array;
}

py::array_t<double> vector_to_array(const std::vector<double>& values) {
    py::array_t<double> array(values.size());
    auto* data = static_cast<double*>(array.request().ptr);
    std::copy(values.begin(), values.end(), data);
    return array;
}

py::array_t<std::int32_t> vector_to_matrix(const std::vector<std::int32_t>& values, std::int32_t width) {
    py::array_t<std::int32_t> array({static_cast<py::ssize_t>(values.size() / width),
                                     static_cast<py::ssize_t>(width)});
    auto* data = static_cast<std::int32_t*>(array.request().ptr);
    std::copy(values.begin(), values.end(), data);
    return array;
}

py::array_t<double> vector_to_matrix(const std::vector<double>& values, std::int32_t width) {
    py::array_t<double> array({static_cast<py::ssize_t>(values.size() / width),
                               static_cast<py::ssize_t>(width)});
    auto* data = static_cast<double*>(array.request().ptr);
    std::copy(values.begin(), values.end(), data);
    return array;
}

py::tuple rows_to_csr(std::int32_t atom_count, const std::vector<std::vector<std::int32_t>>& rows) {
    std::vector<std::int32_t> offsets;
    std::vector<std::int32_t> indices;
    offsets.reserve(static_cast<std::size_t>(atom_count) + 1);
    offsets.push_back(0);

    for (std::int32_t i = 0; i < atom_count; ++i) {
        if (static_cast<std::size_t>(i) < rows.size()) {
            std::vector<std::int32_t> row = rows[static_cast<std::size_t>(i)];
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
            indices.insert(indices.end(), row.begin(), row.end());
        }
        offsets.push_back(static_cast<std::int32_t>(indices.size()));
    }

    return py::make_tuple(vector_to_array(offsets), vector_to_array(indices));
}

py::tuple rows_to_csr_from_pairs(
        std::int32_t atom_count,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> pairs) {
    auto pair_info = pairs.unchecked<2>();
    std::vector<std::vector<std::int32_t>> rows(static_cast<std::size_t>(atom_count));

    for (py::ssize_t i = 0; i < pair_info.shape(0); ++i) {
        std::int32_t a = pair_info(i, 0);
        std::int32_t b = pair_info(i, 1);
        if (a == b) {
            continue;
        }
        if (a > b) {
            std::swap(a, b);
        }
        rows[static_cast<std::size_t>(a)].push_back(b);
    }

    return rows_to_csr(atom_count, rows);
}

py::tuple expand_residue_templates(
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> residue_atoms,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> bond_local,
        py::array_t<double, py::array::c_style | py::array::forcecast> bond_params,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> angle_local,
        py::array_t<double, py::array::c_style | py::array::forcecast> angle_params,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> dihedral_local,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> dihedral_periodicity,
        py::array_t<double, py::array::c_style | py::array::forcecast> dihedral_params,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> nb14_local,
        py::array_t<double, py::array::c_style | py::array::forcecast> nb14_params) {
    auto residue_info = residue_atoms.unchecked<2>();
    auto bond_local_info = bond_local.unchecked<2>();
    auto bond_param_info = bond_params.unchecked<2>();
    auto angle_local_info = angle_local.unchecked<2>();
    auto angle_param_info = angle_params.unchecked<2>();
    auto dihedral_local_info = dihedral_local.unchecked<2>();
    auto dihedral_periodicity_info = dihedral_periodicity.unchecked<1>();
    auto dihedral_param_info = dihedral_params.unchecked<2>();
    auto nb14_local_info = nb14_local.unchecked<2>();
    auto nb14_param_info = nb14_params.unchecked<2>();

    const auto residue_count = residue_info.shape(0);

    std::vector<std::int32_t> bond_atoms_out;
    std::vector<double> bond_params_out;
    std::vector<std::int32_t> angle_atoms_out;
    std::vector<double> angle_params_out;
    std::vector<std::int32_t> dihedral_atoms_out;
    std::vector<std::int32_t> dihedral_periodicity_out;
    std::vector<double> dihedral_params_out;
    std::vector<std::int32_t> nb14_atoms_out;
    std::vector<double> nb14_params_out;

    bond_atoms_out.reserve(static_cast<std::size_t>(residue_count * bond_local_info.shape(0) * 2));
    bond_params_out.reserve(static_cast<std::size_t>(residue_count * bond_local_info.shape(0) * 2));
    angle_atoms_out.reserve(static_cast<std::size_t>(residue_count * angle_local_info.shape(0) * 3));
    angle_params_out.reserve(static_cast<std::size_t>(residue_count * angle_local_info.shape(0) * 2));
    dihedral_atoms_out.reserve(static_cast<std::size_t>(residue_count * dihedral_local_info.shape(0) * 4));
    dihedral_periodicity_out.reserve(static_cast<std::size_t>(residue_count * dihedral_local_info.shape(0)));
    dihedral_params_out.reserve(static_cast<std::size_t>(residue_count * dihedral_local_info.shape(0) * 2));
    nb14_atoms_out.reserve(static_cast<std::size_t>(residue_count * nb14_local_info.shape(0) * 2));
    nb14_params_out.reserve(static_cast<std::size_t>(residue_count * nb14_local_info.shape(0) * 2));

    for (py::ssize_t residue = 0; residue < residue_count; ++residue) {
        for (py::ssize_t row = 0; row < bond_local_info.shape(0); ++row) {
            std::int32_t a = residue_info(residue, bond_local_info(row, 0));
            std::int32_t b = residue_info(residue, bond_local_info(row, 1));
            if (a > b) {
                std::swap(a, b);
            }
            bond_atoms_out.push_back(a);
            bond_atoms_out.push_back(b);
            bond_params_out.push_back(bond_param_info(row, 0));
            bond_params_out.push_back(bond_param_info(row, 1));
        }

        for (py::ssize_t row = 0; row < angle_local_info.shape(0); ++row) {
            std::int32_t a = residue_info(residue, angle_local_info(row, 0));
            std::int32_t b = residue_info(residue, angle_local_info(row, 1));
            std::int32_t c = residue_info(residue, angle_local_info(row, 2));
            if (a > c) {
                std::swap(a, c);
            }
            angle_atoms_out.push_back(a);
            angle_atoms_out.push_back(b);
            angle_atoms_out.push_back(c);
            angle_params_out.push_back(angle_param_info(row, 0));
            angle_params_out.push_back(angle_param_info(row, 1));
        }

        for (py::ssize_t row = 0; row < dihedral_local_info.shape(0); ++row) {
            std::int32_t a = residue_info(residue, dihedral_local_info(row, 0));
            std::int32_t b = residue_info(residue, dihedral_local_info(row, 1));
            std::int32_t c = residue_info(residue, dihedral_local_info(row, 2));
            std::int32_t d = residue_info(residue, dihedral_local_info(row, 3));
            if (a > d) {
                std::swap(a, d);
                std::swap(b, c);
            }
            dihedral_atoms_out.push_back(a);
            dihedral_atoms_out.push_back(b);
            dihedral_atoms_out.push_back(c);
            dihedral_atoms_out.push_back(d);
            dihedral_periodicity_out.push_back(dihedral_periodicity_info(row));
            dihedral_params_out.push_back(dihedral_param_info(row, 0));
            dihedral_params_out.push_back(dihedral_param_info(row, 1));
        }

        for (py::ssize_t row = 0; row < nb14_local_info.shape(0); ++row) {
            std::int32_t a = residue_info(residue, nb14_local_info(row, 0));
            std::int32_t b = residue_info(residue, nb14_local_info(row, 1));
            if (a > b) {
                std::swap(a, b);
            }
            nb14_atoms_out.push_back(a);
            nb14_atoms_out.push_back(b);
            nb14_params_out.push_back(nb14_param_info(row, 0));
            nb14_params_out.push_back(nb14_param_info(row, 1));
        }
    }

    return py::make_tuple(
        vector_to_matrix(bond_atoms_out, 2),
        vector_to_matrix(bond_params_out, 2),
        vector_to_matrix(angle_atoms_out, 3),
        vector_to_matrix(angle_params_out, 2),
        vector_to_matrix(dihedral_atoms_out, 4),
        vector_to_array(dihedral_periodicity_out),
        vector_to_matrix(dihedral_params_out, 2),
        vector_to_matrix(nb14_atoms_out, 2),
        vector_to_matrix(nb14_params_out, 2));
}

struct BondRecord {
    std::int32_t a;
    std::int32_t b;
    double k;
    double r0;
};

struct AngleRecord {
    std::int32_t a;
    std::int32_t b;
    std::int32_t c;
    double k;
    double theta;
};

struct DihedralRecord {
    std::int32_t a;
    std::int32_t b;
    std::int32_t c;
    std::int32_t d;
    std::int32_t periodicity;
    double k;
    double phi0;
};

template <typename... Args>
void append_format(std::string& out, const char* fmt, Args... args) {
    char buffer[256];
    const int written = std::snprintf(buffer, sizeof(buffer), fmt, args...);
    if (written > 0) {
        out.append(buffer, static_cast<std::size_t>(written));
    }
}

std::string format_bond(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> atoms,
                        py::array_t<double, py::array::c_style | py::array::forcecast> params) {
    auto atom_info = atoms.unchecked<2>();
    auto param_info = params.unchecked<2>();
    std::vector<BondRecord> records;
    records.reserve(static_cast<std::size_t>(atom_info.shape(0)));
    for (py::ssize_t i = 0; i < atom_info.shape(0); ++i) {
        records.push_back({atom_info(i, 0), atom_info(i, 1), param_info(i, 0), param_info(i, 1)});
    }
    if (records.empty()) {
        return "";
    }
    std::sort(records.begin(), records.end(), [](const BondRecord& left, const BondRecord& right) {
        return std::tie(left.a, left.b) < std::tie(right.a, right.b);
    });
    std::string out;
    append_format(out, "%zu\n", records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        append_format(out, "%d %d %f %f", record.a, record.b, record.k, record.r0);
        if (i + 1 < records.size()) {
            out.push_back('\n');
        }
    }
    return out;
}

std::string format_angle(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> atoms,
                         py::array_t<double, py::array::c_style | py::array::forcecast> params) {
    auto atom_info = atoms.unchecked<2>();
    auto param_info = params.unchecked<2>();
    std::vector<AngleRecord> records;
    records.reserve(static_cast<std::size_t>(atom_info.shape(0)));
    for (py::ssize_t i = 0; i < atom_info.shape(0); ++i) {
        records.push_back({atom_info(i, 0), atom_info(i, 1), atom_info(i, 2), param_info(i, 0), param_info(i, 1)});
    }
    if (records.empty()) {
        return "";
    }
    std::sort(records.begin(), records.end(), [](const AngleRecord& left, const AngleRecord& right) {
        return std::tie(left.a, left.b, left.c) < std::tie(right.a, right.b, right.c);
    });
    std::string out;
    append_format(out, "%zu\n", records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        append_format(out, "%d %d %d %f %f", record.a, record.b, record.c, record.k, record.theta);
        if (i + 1 < records.size()) {
            out.push_back('\n');
        }
    }
    return out;
}

std::string format_dihedral(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> atoms,
                            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> periodicity,
                            py::array_t<double, py::array::c_style | py::array::forcecast> params) {
    auto atom_info = atoms.unchecked<2>();
    auto periodicity_info = periodicity.unchecked<1>();
    auto param_info = params.unchecked<2>();
    std::vector<DihedralRecord> records;
    records.reserve(static_cast<std::size_t>(atom_info.shape(0)));
    for (py::ssize_t i = 0; i < atom_info.shape(0); ++i) {
        records.push_back({atom_info(i, 0), atom_info(i, 1), atom_info(i, 2), atom_info(i, 3),
                           periodicity_info(i), param_info(i, 0), param_info(i, 1)});
    }
    if (records.empty()) {
        return "";
    }
    std::sort(records.begin(), records.end(), [](const DihedralRecord& left, const DihedralRecord& right) {
        return std::tie(left.a, left.b, left.c, left.d, left.periodicity, left.k, left.phi0) <
               std::tie(right.a, right.b, right.c, right.d, right.periodicity, right.k, right.phi0);
    });
    std::string out;
    append_format(out, "%zu\n", records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        append_format(out, "%d %d %d %d %d %f %f", record.a, record.b, record.c, record.d,
                      record.periodicity, record.k, record.phi0);
        if (i + 1 < records.size()) {
            out.push_back('\n');
        }
    }
    return out;
}

std::string format_nb14(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> atoms,
                        py::array_t<double, py::array::c_style | py::array::forcecast> params) {
    return format_bond(atoms, params);
}

std::string format_exclude(std::int32_t atom_count,
                           py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> offsets,
                           py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> indices) {
    auto offset_info = offsets.unchecked<1>();
    auto index_info = indices.unchecked<1>();
    std::string out;
    append_format(out, "%d %zd\n", atom_count, index_info.shape(0));
    for (std::int32_t i = 0; i < atom_count; ++i) {
        const auto start = offset_info(i);
        const auto end = offset_info(i + 1);
        append_format(out, "%d ", end - start);
        for (std::int32_t j = start; j < end; ++j) {
            append_format(out, "%d", index_info(j));
            if (j + 1 < end) {
                out.push_back(' ');
            }
        }
        out.push_back('\n');
    }
    return out;
}

PYBIND11_MODULE(_compiled_topology_cpp, m) {
    m.doc() = "Optional C++ helpers for Xponge compiled topology arrays";
    m.def("rows_to_csr", &rows_to_csr, py::arg("atom_count"), py::arg("rows"));
    m.def("rows_to_csr_from_pairs", &rows_to_csr_from_pairs, py::arg("atom_count"), py::arg("pairs"));
    m.def("expand_residue_templates", &expand_residue_templates,
          py::arg("residue_atoms"),
          py::arg("bond_local"), py::arg("bond_params"),
          py::arg("angle_local"), py::arg("angle_params"),
          py::arg("dihedral_local"), py::arg("dihedral_periodicity"), py::arg("dihedral_params"),
          py::arg("nb14_local"), py::arg("nb14_params"));
    m.def("format_bond", &format_bond, py::arg("atoms"), py::arg("params"));
    m.def("format_angle", &format_angle, py::arg("atoms"), py::arg("params"));
    m.def("format_dihedral", &format_dihedral, py::arg("atoms"), py::arg("periodicity"), py::arg("params"));
    m.def("format_nb14", &format_nb14, py::arg("atoms"), py::arg("params"));
    m.def("format_exclude", &format_exclude, py::arg("atom_count"), py::arg("offsets"), py::arg("indices"));
}
