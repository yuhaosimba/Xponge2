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
    m.def("format_bond", &format_bond, py::arg("atoms"), py::arg("params"));
    m.def("format_angle", &format_angle, py::arg("atoms"), py::arg("params"));
    m.def("format_dihedral", &format_dihedral, py::arg("atoms"), py::arg("periodicity"), py::arg("params"));
    m.def("format_nb14", &format_nb14, py::arg("atoms"), py::arg("params"));
    m.def("format_exclude", &format_exclude, py::arg("atom_count"), py::arg("offsets"), py::arg("indices"));
}
