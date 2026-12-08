
```
#git archive --format=zip -o colab_project.zip HEAD
git ls-files | tar -a -cf colab_project.zip -T -
tar -tf colab_project.zip

!rm -rf /content/dev_scratch /content/doc /content/experiments /content/io_fit

!unzip -oq /content/colab_project.zip -d /content/project
%cd /content/project

```
