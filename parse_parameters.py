import json
import shlex

with open("parameters.json","r",encoding="utf-8") as f:
  data = json.load(f)
  
print(data)

with open("parameters.py","w") as f:
  for (key,value) in data.items():
    for (keyc,valuec) in value.items():
      if keyc[:11]!="__comment__":
        if type(valuec) is str:
          f.write(keyc + '="' + str(valuec) + '"\n')
        else:
          f.write(keyc + "=" + str(valuec) + "\n")
      else:
        f.write("# " + str(valuec)+"\n")      

with open("parameters.h","w") as f:
  for (key,value) in data.items():
    for (keyc,valuec) in value.items():
      if keyc[:11]!="__comment__":
        if type(valuec) is str:
          f.write('#define ' + keyc + ' "' + str(valuec) + '"\n')   
        else:
          f.write("#define " + keyc + " " + str(valuec) + "\n") 
      else:
        f.write("/* " + str(valuec) + " */\n")

# newline="\n" because bash can't handle Windows (CRLF) line endings
with open("parameters.sh","w",newline="\n") as f:
  for (key,value) in data.items():
    for (keyc,valuec) in value.items():
      if keyc[:11]!="__comment__":
        # shlex.quote adds quotes only where the shell needs them
        f.write(keyc + "=" + shlex.quote(str(valuec)) + "\n")
      else:
        f.write("# " + str(valuec) + "\n")