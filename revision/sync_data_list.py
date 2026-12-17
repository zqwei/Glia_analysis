"""Compare the data list of the revision recordings with the Google sheet it comes from, to find new data.

The sheet (shared by link, read without a login):
https://docs.google.com/spreadsheets/d/1r-wZch3oaeT_HhU9bt-qPaTseu3lvVPo8m85Ukb_DrU/edit?gid=716194474

python sync_data_list.py                 only report: new rows, rows that disappeared, changed values
python sync_data_list.py --apply         also append the new rows to Datalists/data_list_revision.csv
                                         (save_dir is made from the data_loc, the columns included_fish, excluded_fish and
                                         note_for_exclusion stay empty; rows that already exist are never changed)
python sync_data_list.py --list FILE     use another data list (for tests)
"""
import csv
import io
import os
import sys
import urllib.request

SHEET_ID = '1r-wZch3oaeT_HhU9bt-qPaTseu3lvVPo8m85Ukb_DrU'
SHEET_GID = '716194474'
SHEET_URL = f'https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={SHEET_GID}'
DATA_LIST = '/groups/ahrens/home/weiz/Projects/Glia_analysis/Datalists/data_list_revision.csv'
SAVE_ROOT = '/nrs/ahrens/Ziqiang/Jing_Glia_project/revision_data'


def read_sheet():
    with urllib.request.urlopen(SHEET_URL, timeout=30) as response:
        text = response.read().decode('utf-8')
    return list(csv.DictReader(io.StringIO(text)))


def read_list(path):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def key_of(row):
    return (row['date'], row['fish'])


def save_dir_of(row):
    """/nrs/.../revision_data/<date>/<fish>/<folder of the recording>"""
    folder = os.path.basename(row['data_loc'].rstrip('/'))
    return f"{SAVE_ROOT}/{row['date']}/{row['fish']}/{folder}"


def main():
    arguments = sys.argv[1:]
    path = arguments[arguments.index('--list') + 1] if '--list' in arguments else DATA_LIST
    sheet_rows = read_sheet()
    fields, my_rows = read_list(path)
    sheet_by_key = {key_of(r): r for r in sheet_rows}
    my_by_key = {key_of(r): r for r in my_rows}

    new_keys = [key for key in sheet_by_key if key not in my_by_key]
    gone_keys = [key for key in my_by_key if key not in sheet_by_key]
    print(f'sheet: {len(sheet_rows)} rows, data list: {len(my_rows)} rows')

    for key in new_keys:
        row = sheet_by_key[key]
        found = os.path.isdir(row['data_loc'])
        print(f"NEW      {key[0]} {key[1]}  {row['drug']}  drug {row['add_start']}-{row['add_end']} s  (folder on nearline: {'yes' if found else 'NOT FOUND'})")
    for key in gone_keys:
        print(f'MISSING  {key[0]} {key[1]} is in the data list but not in the sheet any more')
    for key, row in sheet_by_key.items():
        if key in my_by_key:
            for column in row:
                if column in my_by_key[key] and my_by_key[key][column].strip() != row[column].strip():
                    print(f"CHANGED  {key[0]} {key[1]}  {column}: data list '{my_by_key[key][column]}' -> sheet '{row[column]}'")
    if not new_keys and not gone_keys:
        print('no new or missing rows')

    if '--apply' in arguments and new_keys:
        for key in new_keys:
            new_row = {column: '' for column in fields}
            new_row.update({column: value for column, value in sheet_by_key[key].items() if column in new_row})
            new_row['save_dir'] = save_dir_of(new_row)
            my_rows.append(new_row)
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\r\n')
            writer.writeheader()
            writer.writerows(my_rows)
        print(f'{len(new_keys)} new row(s) appended to {path}')
    elif new_keys:
        print('run with --apply to append the new rows')


if __name__ == '__main__':
    main()
