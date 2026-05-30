#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from zipfile import ZipFile
import os


# In[ ]:


with ZipFile('data.zip') as zip_ref:
    zip_ref.extractall()


# In[ ]:




