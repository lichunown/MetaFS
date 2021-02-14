import os


def append_to_txt(path, string, prefix='', suffix=''):
    path_dir = os.path.split(path)[0]
    if not os.path.exists(path_dir):
        os.makedirs(path_dir)

    with open(path, 'a+') as f:
        f.write(prefix + str(string) + suffix + '\n')