#!/usr/bin/env python3
"""Decode the NVIDIA 470.256.02 RM class and exported-control tables.

The 470 module is a relocatable ELF, so every pointer is represented by an
ELF relocation.  This decoder resolves those relocations and recovers the
complete NVOC class database and every exported RM-control method from the
470 oracle:

  * the resource list is a 56-byte-record table in ``.data``.  Each record
    carries an external class ID and points to an internal ``NVOC_CLASS_DEF``
    in ``.rodata``;
  * an ``NVOC_CLASS_DEF`` carries the object size and internal class ID, the
    object-constructor and destructor paths, its cast information, and an
    optional exported-method table;
  * an exported-method table is an array of 32-byte
    ``NVOC_EXPORTED_METHOD_DEF`` records: handler pointer, flags, access
    right, method ID, and parameter size.

The three ancestor-only classes are included as well.  They are not rows in
the resource list, but their exported methods are reachable through a
resource class's cast chain and therefore belong in the control catalogue.

Usage:
    decode_rmapi_tables.py nvidia.ko
    decode_rmapi_tables.py nvidia.ko --out-json catalogue.json \
        --out-text catalogue.txt
"""

import argparse
import collections
import hashlib
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from find_kepler_hal_bodies import Elf  # noqa: E402

EXPECTED_SHA256 = "4cb77d9dfb3ce96d9d134bce21fe33007e636c5fae96a13e2d1e12f5d7ba20ac"
RESOURCE_RECORD_SIZE = 56
METHOD_RECORD_SIZE = 32
CLASS_DEF_SIZE = 0x28
CLASS_DEF_EXPORT_INFO_OFFSET = 0x20
EXPORT_INFO_SIZE = 16


class DecodeError(RuntimeError):
    """The module does not have the exact structure recovered from 470."""


class Decoder:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.elf = Elf(self.path)
        self.raw = self.elf.data
        self.sha256 = hashlib.sha256(self.raw).hexdigest()
        self.relocations = self.elf.relocations()
        self.symbols = self.elf.symbols
        self.sections = self.elf.sections
        self.by_name = self.elf.by_name
        self.data_index = self.by_name[".data"]
        self.bss_index = self.by_name[".bss"]
        self.rodata_index = self.by_name[".rodata"]
        self.text_index = self.by_name[".text"]
        self._section_bytes = {}
        self._symbols_at = collections.defaultdict(list)
        for name, stype, shndx, value, size in self.symbols:
            if isinstance(shndx, int) and 0 <= shndx < len(self.sections) and name:
                self._symbols_at[(shndx, value)].append((name, stype, size))

    def section_bytes(self, index):
        if index not in self._section_bytes:
            header = self.sections[index][1]
            if header[1] == 8:  # SHT_NOBITS: .bss is zero at runtime.
                self._section_bytes[index] = bytes(header[5])
            else:
                start = header[4]
                self._section_bytes[index] = self.raw[start:start + header[5]]
        return self._section_bytes[index]

    def u32(self, section, offset):
        blob = self.section_bytes(section)
        if offset < 0 or offset + 4 > len(blob):
            raise DecodeError(
                f"u32 at {self.sections[section][0]}+{offset:#x} is out of bounds")
        return struct.unpack_from("<I", blob, offset)[0]

    def u16(self, section, offset):
        blob = self.section_bytes(section)
        if offset < 0 or offset + 2 > len(blob):
            raise DecodeError(
                f"u16 at {self.sections[section][0]}+{offset:#x} is out of bounds")
        return struct.unpack_from("<H", blob, offset)[0]

    def resolve(self, section, offset):
        """Resolve one relocation to (target section, target offset, symbol)."""
        entry = self.relocations.get(section, {}).get(offset)
        if entry is None:
            return None
        _rtype, symbol_index, addend = entry
        if symbol_index >= len(self.symbols):
            return None
        name, _stype, shndx, value, _size = self.symbols[symbol_index]
        if not isinstance(shndx, int) or not 0 <= shndx < len(self.sections):
            return None
        return (shndx, value + addend, name)

    def symbol_at(self, section, address, stype=None):
        """The most specific symbol exactly at an address."""
        candidates = self._symbols_at.get((section, address), ())
        if stype is not None:
            candidates = tuple(candidate for candidate in candidates
                               if candidate[1] == stype)
        if not candidates:
            return None
        # Prefer the symbol with the greatest declared extent.  If extents are
        # equal, lexical order makes the result deterministic.
        return sorted(candidates, key=lambda item: (-item[2], item[0]))[0][0]

    def pointer(self, section, offset):
        """A resolved pointer as a JSON-friendly object."""
        resolved = self.resolve(section, offset)
        if resolved is None:
            return None
        target_section, target_offset, relocation_symbol = resolved
        return {
            "section": self.sections[target_section][0],
            "offset": target_offset,
            "symbol": self.symbol_at(target_section, target_offset),
            "relocation_symbol": relocation_symbol,
        }

    def valid_class_def(self, address, require_create=True):
        if address < 0 or address + CLASS_DEF_SIZE > len(self.section_bytes(self.rodata_index)):
            return False
        object_size = self.u32(self.rodata_index, address)
        class_id = self.u32(self.rodata_index, address + 4)
        provider = self.resolve(self.rodata_index, address + 0x08)
        create = self.resolve(self.rodata_index, address + 0x10)
        cast = self.resolve(self.rodata_index, address + 0x18)
        export_info = self.resolve(self.rodata_index, address + CLASS_DEF_EXPORT_INFO_OFFSET)
        create_valid = create is None or create[0] == self.text_index
        return (
            0x40 <= object_size <= 0x10000
            and object_size % 8 == 0
            and class_id != 0
            and class_id <= 0xFFFFFF
            and provider is not None and provider[0] == self.rodata_index
            and create_valid
            and (not require_create or (create is not None and create[0] == self.text_index))
            and cast is not None and cast[0] == self.rodata_index
            and (export_info is None or export_info[0] == self.rodata_index)
        )

    def resource_record(self, offset):
        """Decode the resource-list row at an offset, or return None."""
        class_pointer = self.resolve(self.data_index, offset + 0x08)
        if class_pointer is None or class_pointer[0] != self.rodata_index:
            return None
        class_def = class_pointer[1]
        if not self.valid_class_def(class_def):
            return None
        external_id = self.u32(self.data_index, offset)
        if external_id > 0xFFFF:
            return None
        return {
            "offset": offset,
            "external_class_id": external_id,
            "class_def": class_def,
            "resource_flags": self.u32(self.data_index, offset + 0x24),
            "word_0x10": self.u32(self.data_index, offset + 0x10),
            "word_0x14": self.u32(self.data_index, offset + 0x14),
            "word_0x1c": self.u32(self.data_index, offset + 0x1C),
            "word_0x2c": self.u32(self.data_index, offset + 0x2C),
            "word_0x30": self.u32(self.data_index, offset + 0x30),
            "word_0x34": self.u32(self.data_index, offset + 0x34),
            "allowed_parents": self.allowed_parents(offset),
        }

    def allowed_parents(self, record_offset):
        parent_pointer = self.resolve(self.data_index, record_offset + 0x18)
        if parent_pointer is None:
            return []
        section, offset, _symbol = parent_pointer
        if section not in (self.data_index, self.bss_index):
            raise DecodeError(
                f"resource record {record_offset:#x} has a parent list outside .data/.bss")
        parents = []
        while True:
            value = self.u32(section, offset + 4 * len(parents))
            if value == 0:
                return parents
            parents.append(value)
            if len(parents) > 64:
                raise DecodeError(
                    f"resource record {record_offset:#x} has an unterminated parent list")

    def find_resource_list(self):
        candidates = {}
        for offset in self.relocations.get(self.data_index, {}):
            record = self.resource_record(offset - 8)
            if record is not None:
                candidates[record["offset"]] = record
        runs = []
        for start in sorted(candidates):
            run = []
            offset = start
            while offset in candidates:
                run.append(candidates[offset])
                offset += RESOURCE_RECORD_SIZE
            runs.append(run)
        if not runs:
            raise DecodeError("no 470 RM resource-list records were found")
        longest = max(len(run) for run in runs)
        winners = [run for run in runs if len(run) == longest]
        if len(winners) != 1:
            raise DecodeError(
                f"the RM resource list is ambiguous: {len(winners)} runs of {longest} records")
        run = winners[0]
        if len(run) > 1 and run[1]["offset"] - run[0]["offset"] != RESOURCE_RECORD_SIZE:
            raise DecodeError("the RM resource list does not have a 56-byte stride")
        external_ids = [record["external_class_id"] for record in run]
        if len(set(external_ids)) != len(external_ids):
            raise DecodeError("the RM resource list has duplicate external class IDs")
        return run

    def decode_methods(self, export_info_address, array_address, count):
        methods = []
        for index in range(count):
            offset = array_address + index * METHOD_RECORD_SIZE
            handler = self.resolve(self.rodata_index, offset)
            if handler is None or handler[0] != self.text_index:
                raise DecodeError(
                    f"exported method {index} at {array_address:#x} has no text handler")
            flags = self.u32(self.rodata_index, offset + 0x08)
            access = self.u32(self.rodata_index, offset + 0x0C)
            method_id = self.u32(self.rodata_index, offset + 0x10)
            parameter_size = self.u32(self.rodata_index, offset + 0x14)
            if method_id in (0, 0xFFFFFFFF) or access > 0xFFFF:
                raise DecodeError(
                    f"exported method {index} at {array_address:#x} has invalid fields")
            if parameter_size > 0x100000:
                raise DecodeError(
                    f"exported method {index} at {array_address:#x} has an invalid size")
            methods.append({
                "index": index,
                "id": method_id,
                "flags": flags,
                "access": access,
                "parameter_size": parameter_size,
                "handler": {
                    "section": ".text",
                    "offset": handler[1],
                    "symbol": self.symbol_at(self.text_index, handler[1], stype=2),
                    "relocation_symbol": handler[2],
                },
            })
        return methods

    def valid_export_info(self, address):
        if address < 0 or address + EXPORT_INFO_SIZE > len(self.section_bytes(self.rodata_index)):
            return None
        count = self.u32(self.rodata_index, address)
        if count == 0 or count > 5000:
            return None
        array_pointer = self.resolve(self.rodata_index, address + 8)
        if array_pointer is None or array_pointer[0] != self.rodata_index:
            return None
        array_address = array_pointer[1]
        if array_address + count * METHOD_RECORD_SIZE > len(self.section_bytes(self.rodata_index)):
            return None
        for index in range(count):
            offset = array_address + index * METHOD_RECORD_SIZE
            handler = self.resolve(self.rodata_index, offset)
            if handler is None or handler[0] != self.text_index:
                return None
            method_id = self.u32(self.rodata_index, offset + 0x10)
            access = self.u32(self.rodata_index, offset + 0x0C)
            parameter_size = self.u32(self.rodata_index, offset + 0x14)
            if method_id in (0, 0xFFFFFFFF) or access > 0xFFFF:
                return None
            if parameter_size > 0x100000:
                return None
        return count, array_address

    def find_export_tables(self):
        """Every valid exported-method table and its owning class definition."""
        tables = {}
        for name, stype, shndx, address, size in self.symbols:
            if stype != 1 or shndx != self.rodata_index or size != EXPORT_INFO_SIZE:
                continue
            valid = self.valid_export_info(address)
            if valid is None:
                continue
            count, array_address = valid
            owners = []
            for site in self.relocations.get(self.rodata_index, {}):
                resolved = self.resolve(self.rodata_index, site)
                if resolved is None or resolved[0] != self.rodata_index:
                    continue
                if resolved[1] != address:
                    continue
                class_def = site - CLASS_DEF_EXPORT_INFO_OFFSET
                if class_def >= 0 and self.valid_class_def(class_def, require_create=False):
                    owners.append(class_def)
            if len(owners) != 1:
                raise DecodeError(
                    f"export table {address:#x} has {len(owners)} class-definition owners")
            tables[owners[0]] = {
                "export_info": address,
                "export_info_symbol": name,
                "count": count,
                "array": array_address,
                "methods": self.decode_methods(address, array_address, count),
            }
        return tables

    def decode_cast_info(self, class_def):
        cast_pointer = self.resolve(self.rodata_index, class_def + 0x18)
        if cast_pointer is None:
            raise DecodeError(f"class definition {class_def:#x} has no cast information")
        cast_info = cast_pointer[1]
        count = self.u32(self.rodata_index, cast_info)
        relatives = []
        destructor = None
        for index in range(count):
            relative_pointer = self.resolve(self.rodata_index, cast_info + 8 + 8 * index)
            if relative_pointer is None or relative_pointer[0] != self.rodata_index:
                raise DecodeError(
                    f"class definition {class_def:#x} has an invalid cast relative")
            relative = relative_pointer[1]
            ancestor_pointer = self.resolve(self.rodata_index, relative)
            if ancestor_pointer is None or ancestor_pointer[0] != self.rodata_index:
                raise DecodeError(
                    f"class definition {class_def:#x} has an invalid RTTI record")
            ancestor_def = ancestor_pointer[1]
            ancestor_id = self.u32(self.rodata_index, ancestor_def + 4)
            relatives.append(ancestor_id)
            if ancestor_def == class_def:
                destructor_pointer = self.resolve(self.rodata_index, relative + 8)
                if destructor_pointer is not None and destructor_pointer[0] == self.text_index:
                    destructor = {
                        "section": ".text",
                        "offset": destructor_pointer[1],
                        "symbol": self.symbol_at(self.text_index, destructor_pointer[1], stype=2),
                    }
        if not relatives or relatives[0] != self.u32(self.rodata_index, class_def + 4):
            raise DecodeError(
                f"class definition {class_def:#x} does not name itself in its cast table")
        return relatives[1:], destructor

    def decode(self):
        if self.sha256 != EXPECTED_SHA256:
            raise DecodeError(
                f"unexpected oracle digest {self.sha256}; expected {EXPECTED_SHA256}")
        resources = self.find_resource_list()
        export_tables = self.find_export_tables()
        resource_by_class = collections.defaultdict(list)
        for record in resources:
            resource_by_class[record["class_def"]].append(record)

        class_defs = sorted(set(resource_by_class) | set(export_tables))
        classes = []
        for class_def in class_defs:
            object_size = self.u32(self.rodata_index, class_def)
            internal_class_id = self.u32(self.rodata_index, class_def + 4)
            provider_pointer = self.resolve(self.rodata_index, class_def + 0x08)
            create_pointer = self.resolve(self.rodata_index, class_def + 0x10)
            cast_pointer = self.resolve(self.rodata_index, class_def + 0x18)
            ancestors, destructor = self.decode_cast_info(class_def)
            records = resource_by_class.get(class_def, [])
            export = export_tables.get(class_def)
            classes.append({
                "internal_class_id": internal_class_id,
                "class_def": {
                    "section": ".rodata",
                    "offset": class_def,
                    "object_size": object_size,
                },
                "provider": self.pointer(self.rodata_index, class_def + 0x08),
                "create": None if create_pointer is None else {
                    "section": ".text",
                    "offset": create_pointer[1],
                    "symbol": self.symbol_at(self.text_index, create_pointer[1], stype=2),
                },
                "destructor": destructor,
                "cast_info": {
                    "section": ".rodata",
                    "offset": cast_pointer[1],
                    "ancestor_class_ids": ancestors,
                },
                "external_class_ids": sorted(record["external_class_id"] for record in records),
                "resource_records": records,
                "exported_methods": export["methods"] if export is not None else [],
                "export_info": None if export is None else {
                    "section": ".rodata",
                    "offset": export["export_info"],
                    "symbol": export["export_info_symbol"],
                    "array": {
                        "section": ".rodata",
                        "offset": export["array"],
                    },
                    "count": export["count"],
                },
            })

        method_count = sum(len(item["exported_methods"]) for item in classes)
        distinct_method_ids = len({
            method["id"]
            for item in classes
            for method in item["exported_methods"]
        })
        expected = {
            "resource_records": 216,
            "internal_class_definitions": 108,
            "exporting_class_definitions": 49,
            "exported_methods": 1633,
            "distinct_method_ids": 1633,
        }
        actual = {
            "resource_records": len(resources),
            "internal_class_definitions": len(class_defs),
            "exporting_class_definitions": len(export_tables),
            "exported_methods": method_count,
            "distinct_method_ids": distinct_method_ids,
        }
        if actual != expected:
            raise DecodeError(f"unexpected catalogue totals: {actual}, expected {expected}")

        return {
            "source": {
                "path": str(self.path),
                "sha256": self.sha256,
                "size": len(self.raw),
            },
            "layout": {
                "resource_record_size": RESOURCE_RECORD_SIZE,
                "method_record_size": METHOD_RECORD_SIZE,
                "class_def_size": CLASS_DEF_SIZE,
                "export_info_size": EXPORT_INFO_SIZE,
            },
            "resource_list": {
                "section": ".data",
                "offset": resources[0]["offset"],
                "count": len(resources),
            },
            "counts": actual,
            "classes": classes,
        }


def format_pointer(pointer):
    if pointer is None:
        return "-"
    symbol = pointer.get("symbol") or pointer.get("relocation_symbol") or "-"
    return f"{symbol}@{pointer['offset']:#x}"


def render_text(catalogue):
    source = catalogue["source"]
    counts = catalogue["counts"]
    lines = [
        "NVIDIA 470.256.02 RM class and exported-control catalogue",
        "",
        f"source: {source['path']}",
        f"  size:   {source['size']}",
        f"  sha256: {source['sha256']}",
        "",
        "=== totals ===",
        f"  resource-list rows:            {counts['resource_records']}",
        f"  internal class definitions:     {counts['internal_class_definitions']}",
        f"  classes with exported methods: {counts['exporting_class_definitions']}",
        f"  exported methods:               {counts['exported_methods']}",
        f"  distinct method IDs:            {counts['distinct_method_ids']}",
        "",
        "=== layout ===",
        f"  resource list: .data+{catalogue['resource_list']['offset']:#x}, "
        f"{catalogue['resource_list']['count']} records, 56 bytes each",
        "  resource record: external class ID +0, class definition pointer +8, "
        "parent list +0x18, flags +0x24",
        "  class definition: object size +0, internal class ID +4, provider +8, "
        "constructor +0x10, cast information +0x18, export information +0x20",
        "  exported method: handler pointer +0, flags +8, access right +0xc, "
        "method ID +0x10, parameter size +0x14",
        "",
        "=== internal classes ===",
        "external class IDs | internal class ID | object size | methods | constructor | ancestors",
    ]
    for item in catalogue["classes"]:
        external = ", ".join(f"{value:#x}" for value in item["external_class_ids"]) or "-"
        ancestors = ", ".join(f"{value:#08x}" for value in item["cast_info"]["ancestor_class_ids"])
        create = "-" if item["create"] is None else item["create"]["symbol"]
        lines.append(
            f"{external} | {item['internal_class_id']:#08x} | "
            f"{item['class_def']['object_size']:#x} | "
            f"{len(item['exported_methods'])} | {create} | "
            f"{ancestors or '-'}")
    lines.extend([
        "",
        "=== exported methods ===",
        "external class IDs | internal class ID | method ID | parameter size | "
        "flags | access | handler",
    ])
    for item in catalogue["classes"]:
        external = ", ".join(f"{value:#x}" for value in item["external_class_ids"]) or "-"
        for method in item["exported_methods"]:
            handler = method["handler"]["symbol"] or method["handler"]["relocation_symbol"]
            lines.append(
                f"{external} | {item['internal_class_id']:#08x} | {method['id']:#010x} | "
                f"{method['parameter_size']} | {method['flags']:#x} | "
                f"{method['access']} | {handler}")
    lines.extend([
        "",
        "The three ancestor-only exporting classes have no external class ID in the",
        "resource list; their exported methods are included above with '-' in that",
        "column.  All other classes are resource-list classes or aliases of them.",
        "",
    ])
    return "\n".join(lines)


def compact_catalogue(catalogue):
    """Return the review-sized machine-readable form of the catalogue."""
    classes = []
    for item in catalogue["classes"]:
        classes.append({
            "internal_class_id": item["internal_class_id"],
            "class_def_offset": item["class_def"]["offset"],
            "object_size": item["class_def"]["object_size"],
            "external_class_ids": item["external_class_ids"],
            "create": None if item["create"] is None else item["create"]["symbol"],
            "destructor": None if item["destructor"] is None else item["destructor"]["symbol"],
            "ancestors": item["cast_info"]["ancestor_class_ids"],
            "resource_records": [{
                "offset": record["offset"],
                "external_class_id": record["external_class_id"],
                "flags": record["resource_flags"],
                "allowed_parents": record["allowed_parents"],
            } for record in item["resource_records"]],
            "exported_methods": [{
                "id": method["id"],
                "flags": method["flags"],
                "access": method["access"],
                "parameter_size": method["parameter_size"],
                "handler": method["handler"]["symbol"] or method["handler"]["relocation_symbol"],
                "handler_address": method["handler"]["offset"],
            } for method in item["exported_methods"]],
        })
    return {
        "source": catalogue["source"],
        "layout": catalogue["layout"],
        "resource_list": catalogue["resource_list"],
        "counts": catalogue["counts"],
        "classes": classes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built 470 nvidia.ko")
    parser.add_argument("--out-json")
    parser.add_argument("--out-text")
    args = parser.parse_args(argv)

    try:
        catalogue = Decoder(args.module).decode()
    except DecodeError as error:
        raise SystemExit(str(error)) from error

    if args.out_json:
        destination = pathlib.Path(args.out_json)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(compact_catalogue(catalogue), separators=(",", ":")) + "\n")
    if args.out_text:
        destination = pathlib.Path(args.out_text)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(render_text(catalogue))
    counts = catalogue["counts"]
    print(
        f"{counts['resource_records']} resource classes, "
        f"{counts['internal_class_definitions']} internal classes, "
        f"{counts['exporting_class_definitions']} exporting classes, "
        f"{counts['exported_methods']} exported methods "
        f"({counts['distinct_method_ids']} distinct IDs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
