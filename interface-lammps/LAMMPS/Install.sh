# Install/unInstall package files in LAMMPS
# mode = 0/1/2 for uninstall/install/update

mode=$1

# arg1 = file, arg2 = file it depends on

action () {
  if (test $mode = 0) then
    rm -f ../$1
  elif (! cmp -s $1 ../$1) then
    if (test -z "$2" || test -e ../$2) then
      cp $1 ..
      if (test $mode = 2) then
        echo "  updating src/$1"
      fi
    fi
  elif (test -n "$2") then
    if (test ! -e ../$2) then
      rm -f ../$1
    fi
  fi
}

# all package files with no dependencies

for file in *.cpp *.h; do
  action $file
done

# edit 2 Makefile.package files to include/exclude package info
# Use portable temp-file edits (avoiding GNU vs BSD sed -i incompatibilities).

edit_file () {
  target=$1
  shift
  sed "$@" "$target" > "$target.tmp" && mv -f "$target.tmp" "$target" || { rm -f "$target.tmp"; exit 1; }
}

if (test $1 = 1) then

  if (test -e ../Makefile.package) then
    edit_file ../Makefile.package \
      -e 's/[^[:space:]]*mlip[^[:space:]]*[[:space:]]*//g' \
      -e 's|^PKG_INC =[[:space:]]*|&-I../../lib/mlip |' \
      -e 's|^PKG_PATH =[[:space:]]*|&-L../../lib/mlip |' \
      -e 's|^PKG_LIB =[[:space:]]*|&-l_mlip_interface |' \
      -e 's|^PKG_SYSINC =[[:space:]]*|&$(mlip_SYSINC) |' \
      -e 's|^PKG_SYSLIB =[[:space:]]*|&$(mlip_SYSLIB) |' \
      -e 's|^PKG_SYSPATH =[[:space:]]*|&$(mlip_SYSPATH) |'
  fi

  if (test -e ../Makefile.package.settings) then
    edit_file ../Makefile.package.settings -e '/^include.*mlip.*$/d'
    # multiline form needed for BSD sed on macOS
    edit_file ../Makefile.package.settings -e '4 i \
include ..\/..\/lib\/mlip\/Makefile.lammps
'
  fi

elif (test $1 = 0) then

  if (test -e ../Makefile.package) then
    edit_file ../Makefile.package -e 's/[^[:space:]]*mlip[^[:space:]]*[[:space:]]*//g'
  fi

  if (test -e ../Makefile.package.settings) then
    edit_file ../Makefile.package.settings -e '/^include.*mlip.*$/d'
  fi

fi

